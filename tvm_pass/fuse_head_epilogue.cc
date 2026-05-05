/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file fuse_head_epilogue.cc
 * \brief Fuse static-shape linear epilogue kernels.
 */
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/logging.h>
#include <tvm/s_tir/transform.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>

#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tvm {
namespace s_tir {
using namespace tvm::tirx;

namespace {

struct FuseLinearEpilogueStats {
  int visited_primfunc_count{0};
  int matched_candidate_count{0};
  int rewritten_function_count{0};
  int skipped_function_count{0};
  bool has_matmul_intermediate{false};
  bool has_T_add_intermediate{false};
  bool after_has_matmul_intermediate{false};
  bool after_has_T_add_intermediate{false};
  std::vector<std::string> rewritten_function_names;
};

struct IntermediateBufferInfo {
  bool has_matmul_intermediate{false};
  bool has_T_add_intermediate{false};
  int alloc_buffer_count{0};
  std::vector<std::string> intermediate_buffer_names;
};

bool Contains(const std::string& text, const std::string& pattern) {
  return text.find(pattern) != std::string::npos;
}

void UpdateIntermediateBufferInfo(const std::string& name, IntermediateBufferInfo* info) {
  bool is_intermediate = false;
  if (Contains(name, "matmul_intermediate")) {
    info->has_matmul_intermediate = true;
    is_intermediate = true;
  }
  if (Contains(name, "T_add_intermediate")) {
    info->has_T_add_intermediate = true;
    is_intermediate = true;
  }
  if (is_intermediate) {
    for (const std::string& existing : info->intermediate_buffer_names) {
      if (existing == name) {
        return;
      }
    }
    info->intermediate_buffer_names.push_back(name);
  }
}

class IntermediateBufferDetector : public StmtExprVisitor {
 public:
  static IntermediateBufferInfo Detect(const PrimFunc& func) {
    IntermediateBufferDetector detector;
    for (const auto& kv : func->buffer_map) {
      detector.VisitBuffer(kv.second);
    }
    detector(func->body);
    return detector.info_;
  }

 protected:
  void VisitBufferDef(const Buffer& buffer, bool alloc_data) final {
    if (alloc_data) {
      ++info_.alloc_buffer_count;
    }
    VisitBuffer(buffer);
    StmtVisitor::VisitBufferDef(buffer, alloc_data);
  }

  void VisitBufferUse(const Buffer& buffer) final { VisitBuffer(buffer); }

 private:
  void VisitBuffer(const Buffer& buffer) {
    if (!buffer.defined()) {
      return;
    }
    UpdateIntermediateBufferInfo(std::string(buffer->name.c_str()), &info_);
    if (buffer->data.defined()) {
      UpdateIntermediateBufferInfo(std::string(buffer->data->name_hint.c_str()), &info_);
    }
  }

  IntermediateBufferInfo info_;
};

struct LinearEpilogueSpec {
  int64_t m{0};
  int64_t k{0};
  int64_t n{0};
  bool has_relu{false};
};

struct LinearEpilogueBuffers {
  Buffer inputs;
  Buffer weight;
  Buffer bias;
  Buffer output;
};

struct LinearEpilogueCandidate {
  LinearEpilogueSpec spec;
  LinearEpilogueBuffers buffers;
  ffi::Array<Var> params;
  ffi::Map<Var, Buffer> buffer_map;
  IntermediateBufferInfo intermediate_info;
};

struct LinearBlockInfo {
  const SBlockRealizeNode* realize{nullptr};
  std::vector<const ForNode*> loops;
};

struct LinearFunctionInfo {
  std::vector<LinearBlockInfo> blocks;
  std::vector<Buffer> alloc_buffers;
  int store_outside_block_count{0};
};

struct MatmulBlockMatch {
  const LinearBlockInfo* block{nullptr};
  Buffer input;
  Buffer weight;
  Buffer matmul;
  Var m_var;
  Var n_var;
  Var k_var;
  int64_t m{0};
  int64_t k{0};
  int64_t n{0};
};

struct AddBlockMatch {
  const LinearBlockInfo* block{nullptr};
  Buffer bias;
  Buffer result;
  Var m_var;
  Var n_var;
};

struct ReluBlockMatch {
  const LinearBlockInfo* block{nullptr};
  Buffer output;
  Var m_var;
  Var n_var;
};

PrimExpr I64(int64_t value) { return IntImm(DataType::Int(64), value); }

PrimExpr F32(double value) { return FloatImm(DataType::Float(32), value); }

std::optional<int64_t> AsConstInt(const PrimExpr& expr) {
  if (const auto* int_imm = expr.as<IntImmNode>()) {
    return int_imm->value;
  }
  return std::nullopt;
}

std::optional<std::vector<int64_t>> GetConstShape(const Buffer& buffer) {
  if (!buffer.defined()) {
    return std::nullopt;
  }
  std::vector<int64_t> shape;
  shape.reserve(buffer->shape.size());
  for (const PrimExpr& dim : buffer->shape) {
    std::optional<int64_t> value = AsConstInt(dim);
    if (!value.has_value()) {
      return std::nullopt;
    }
    shape.push_back(value.value());
  }
  return shape;
}

bool ShapeEquals(const Buffer& buffer, std::initializer_list<int64_t> expected) {
  std::optional<std::vector<int64_t>> shape = GetConstShape(buffer);
  if (!shape.has_value() || shape->size() != expected.size()) {
    return false;
  }
  size_t i = 0;
  for (int64_t dim : expected) {
    if ((*shape)[i++] != dim) {
      return false;
    }
  }
  return true;
}

bool HasOnlyFloat32Buffers(const std::vector<Buffer>& buffers) {
  for (const Buffer& buffer : buffers) {
    if (!buffer.defined() || buffer->dtype != DataType::Float(32)) {
      return false;
    }
  }
  return true;
}

bool BufferSame(const Buffer& lhs, const Buffer& rhs) {
  return lhs.defined() && rhs.defined() && lhs.same_as(rhs);
}

bool ContainsBuffer(const std::vector<Buffer>& buffers, const Buffer& target) {
  for (const Buffer& buffer : buffers) {
    if (BufferSame(buffer, target)) {
      return true;
    }
  }
  return false;
}

void PushUniqueBuffer(const Buffer& buffer, std::vector<Buffer>* buffers) {
  if (buffer.defined() && !ContainsBuffer(*buffers, buffer)) {
    buffers->push_back(buffer);
  }
}

bool IsFloat32Buffer(const Buffer& buffer) {
  return buffer.defined() && buffer->dtype == DataType::Float(32);
}

bool IsFloat32Zero(const PrimExpr& expr) {
  if (expr.dtype() != DataType::Float(32)) {
    return false;
  }
  if (const auto* imm = expr.as<FloatImmNode>()) {
    return imm->value == 0.0;
  }
  return false;
}

bool HasNoStorePredicate(const BufferStoreNode* store) {
  return !store->predicate.defined() || is_one(store->predicate.value());
}

bool HasNoLoadPredicate(const BufferLoadNode* load) {
  return !load->predicate.defined() || is_one(load->predicate.value());
}

bool AsVar(const PrimExpr& expr, Var* var) {
  if (const auto* var_node = expr.as<VarNode>()) {
    *var = ffi::GetRef<Var>(var_node);
    return true;
  }
  return false;
}

bool RegionPointMatches(const BufferRegion& region, const Buffer& buffer,
                        std::initializer_list<Var> indices) {
  if (!BufferSame(region->buffer, buffer) || region->region.size() != indices.size()) {
    return false;
  }
  size_t i = 0;
  for (const Var& index : indices) {
    const Range& range = region->region[i++];
    if (!range->min.same_as(index) || !is_one(range->extent)) {
      return false;
    }
  }
  return true;
}

bool HasSinglePointWrite(const SBlockNode* block, const Buffer& buffer,
                         std::initializer_list<Var> indices) {
  return block->writes.size() == 1 && RegionPointMatches(block->writes[0], buffer, indices);
}

bool MatchLoad1D(const PrimExpr& expr, const Var& index, Buffer* buffer) {
  const auto* load = expr.as<BufferLoadNode>();
  if (load == nullptr || !HasNoLoadPredicate(load) || load->indices.size() != 1 ||
      !load->indices[0].same_as(index)) {
    return false;
  }
  *buffer = load->buffer;
  return true;
}

bool MatchLoad2D(const PrimExpr& expr, const Var& i, const Var& j, Buffer* buffer) {
  const auto* load = expr.as<BufferLoadNode>();
  if (load == nullptr || !HasNoLoadPredicate(load) || load->indices.size() != 2 ||
      !load->indices[0].same_as(i) || !load->indices[1].same_as(j)) {
    return false;
  }
  *buffer = load->buffer;
  return true;
}

bool MatchLoad2DFromBuffer(const PrimExpr& expr, const Buffer& buffer, const Var& i,
                           const Var& j) {
  Buffer loaded;
  return MatchLoad2D(expr, i, j, &loaded) && BufferSame(loaded, buffer);
}

bool CheckIterVar(const IterVar& iter_var, const Var& var, IterVarType iter_type,
                  int64_t extent) {
  if (!iter_var->var.same_as(var) || iter_var->iter_type != iter_type ||
      !iter_var->dom.defined() || !is_zero(iter_var->dom->min)) {
    return false;
  }
  std::optional<int64_t> actual_extent = AsConstInt(iter_var->dom->extent);
  return actual_extent.has_value() && actual_extent.value() == extent;
}

bool FindAndCheckIterVar(const SBlockNode* block, const Var& var, IterVarType iter_type,
                         int64_t extent) {
  for (const IterVar& iter_var : block->iter_vars) {
    if (iter_var->var.same_as(var)) {
      return CheckIterVar(iter_var, var, iter_type, extent);
    }
  }
  return false;
}

bool CheckInnermostLoopExtents(const LinearBlockInfo& block,
                               std::initializer_list<int64_t> expected_extents) {
  if (block.loops.size() < expected_extents.size()) {
    return false;
  }
  size_t loop_offset = block.loops.size() - expected_extents.size();
  size_t i = 0;
  for (int64_t expected : expected_extents) {
    const ForNode* loop = block.loops[loop_offset + i++];
    if (!is_zero(loop->min) || !loop->HasTrivialStep()) {
      return false;
    }
    std::optional<int64_t> actual = AsConstInt(loop->extent);
    if (!actual.has_value() || actual.value() != expected) {
      return false;
    }
  }
  return true;
}

bool GetSingleReductionVar(const SBlockNode* block, Var* reduce_var) {
  int reduce_count = 0;
  for (const IterVar& iter_var : block->iter_vars) {
    if (iter_var->iter_type == kCommReduce) {
      ++reduce_count;
      *reduce_var = iter_var->var;
    }
  }
  return reduce_count == 1;
}

bool BlockHasOnlyDataParallelIters(const SBlockNode* block) {
  for (const IterVar& iter_var : block->iter_vars) {
    if (iter_var->iter_type != kDataPar) {
      return false;
    }
  }
  return true;
}

class LinearFunctionCollector : public StmtVisitor {
 public:
  static LinearFunctionInfo Collect(const PrimFunc& func) {
    LinearFunctionCollector collector;
    collector.VisitStmt(func->body);
    return collector.info_;
  }

 protected:
  void VisitBufferDef(const Buffer& buffer, bool alloc_data) final {
    if (alloc_data) {
      PushUniqueBuffer(buffer, &info_.alloc_buffers);
    }
    StmtVisitor::VisitBufferDef(buffer, alloc_data);
  }

  void VisitStmt_(const ForNode* loop) final {
    loop_stack_.push_back(loop);
    StmtVisitor::VisitStmt_(loop);
    loop_stack_.pop_back();
  }

  void VisitStmt_(const SBlockRealizeNode* realize) final {
    info_.blocks.push_back(LinearBlockInfo{realize, loop_stack_});
    ++sblock_depth_;
    StmtVisitor::VisitStmt_(realize);
    --sblock_depth_;
  }

  void VisitStmt_(const BufferStoreNode* store) final {
    if (sblock_depth_ == 0) {
      ++info_.store_outside_block_count;
    }
    StmtVisitor::VisitStmt_(store);
  }

 private:
  LinearFunctionInfo info_;
  std::vector<const ForNode*> loop_stack_;
  int sblock_depth_{0};
};

Buffer RenameBufferDataAndName(const Buffer& buffer, const Var& data, const std::string& name) {
  return Buffer(data, buffer->dtype, buffer->shape, buffer->strides, buffer->elem_offset, name,
                buffer->data_alignment, buffer->offset_factor, buffer->buffer_type,
                buffer->axis_separators, buffer->span);
}

bool MatchMatmulProduct(const PrimExpr& expr, const Buffer& accumulator, const Var& m_var,
                        const Var& n_var, const Var& k_var,
                        const std::vector<Buffer>& param_buffers, Buffer* input, Buffer* weight,
                        int64_t* m, int64_t* k, int64_t* n) {
  const auto* mul = expr.as<MulNode>();
  if (mul == nullptr) {
    return false;
  }

  auto try_match = [&](const PrimExpr& lhs, const PrimExpr& rhs) -> bool {
    Buffer maybe_input;
    Buffer maybe_weight;
    if (!MatchLoad2D(lhs, m_var, k_var, &maybe_input) ||
        !MatchLoad2D(rhs, k_var, n_var, &maybe_weight) ||
        !ContainsBuffer(param_buffers, maybe_input) || !ContainsBuffer(param_buffers, maybe_weight) ||
        BufferSame(maybe_input, maybe_weight)) {
      return false;
    }
    std::optional<std::vector<int64_t>> input_shape = GetConstShape(maybe_input);
    std::optional<std::vector<int64_t>> weight_shape = GetConstShape(maybe_weight);
    std::optional<std::vector<int64_t>> accumulator_shape = GetConstShape(accumulator);
    if (!input_shape.has_value() || !weight_shape.has_value() || !accumulator_shape.has_value() ||
        input_shape->size() != 2 || weight_shape->size() != 2 || accumulator_shape->size() != 2) {
      return false;
    }
    int64_t inferred_m = (*input_shape)[0];
    int64_t inferred_k = (*input_shape)[1];
    int64_t inferred_n = (*weight_shape)[1];
    if ((*weight_shape)[0] != inferred_k || (*accumulator_shape)[0] != inferred_m ||
        (*accumulator_shape)[1] != inferred_n) {
      return false;
    }
    *input = maybe_input;
    *weight = maybe_weight;
    *m = inferred_m;
    *k = inferred_k;
    *n = inferred_n;
    return true;
  };

  return try_match(mul->a, mul->b) || try_match(mul->b, mul->a);
}

bool MatchMatmulUpdate(const PrimExpr& expr, const Buffer& accumulator, const Var& m_var,
                       const Var& n_var, const Var& k_var,
                       const std::vector<Buffer>& param_buffers, Buffer* input, Buffer* weight,
                       int64_t* m, int64_t* k, int64_t* n) {
  const auto* add = expr.as<AddNode>();
  if (add == nullptr) {
    return false;
  }

  auto try_match = [&](const PrimExpr& acc_expr, const PrimExpr& product_expr) -> bool {
    return MatchLoad2DFromBuffer(acc_expr, accumulator, m_var, n_var) &&
           MatchMatmulProduct(product_expr, accumulator, m_var, n_var, k_var, param_buffers, input,
                              weight, m, k, n);
  };

  return try_match(add->a, add->b) || try_match(add->b, add->a);
}

bool MatchMatmulBlock(const LinearBlockInfo& block_info, const std::vector<Buffer>& param_buffers,
                      const std::vector<Buffer>& alloc_buffers, MatmulBlockMatch* match,
                      std::string* reason) {
  const SBlockNode* block = block_info.realize->block.get();
  const auto* store = block->body.as<BufferStoreNode>();
  if (store == nullptr || !HasNoStorePredicate(store) || !block_info.realize ||
      !is_one(block_info.realize->predicate)) {
    *reason = "matmul block body is not an unpredicated BufferStore";
    return false;
  }
  if (block->iter_vars.size() != 3) {
    *reason = "matmul block does not have exactly three iter vars";
    return false;
  }
  Var k_var;
  if (!GetSingleReductionVar(block, &k_var)) {
    *reason = "matmul block does not have exactly one reduction axis";
    return false;
  }
  if (store->indices.size() != 2) {
    *reason = "matmul store is not rank-2";
    return false;
  }
  Var m_var;
  Var n_var;
  if (!AsVar(store->indices[0], &m_var) || !AsVar(store->indices[1], &n_var) ||
      m_var.same_as(n_var) || m_var.same_as(k_var) || n_var.same_as(k_var)) {
    *reason = "matmul store indices are not distinct block vars";
    return false;
  }
  Buffer matmul = store->buffer;
  if (!IsFloat32Buffer(matmul) || !ContainsBuffer(alloc_buffers, matmul)) {
    *reason = "matmul result is not a float32 alloc buffer";
    return false;
  }
  if (!block->init.defined()) {
    *reason = "matmul block is missing init";
    return false;
  }
  const auto* init_store = block->init.value().as<BufferStoreNode>();
  if (init_store == nullptr || !HasNoStorePredicate(init_store) ||
      !BufferSame(init_store->buffer, matmul) || init_store->indices.size() != 2 ||
      !init_store->indices[0].same_as(m_var) || !init_store->indices[1].same_as(n_var) ||
      !IsFloat32Zero(init_store->value)) {
    *reason = "matmul init is not matmul[m,n] = 0.0";
    return false;
  }

  Buffer input;
  Buffer weight;
  int64_t m = 0;
  int64_t k = 0;
  int64_t n = 0;
  if (!MatchMatmulUpdate(store->value, matmul, m_var, n_var, k_var, param_buffers, &input, &weight,
                         &m, &k, &n)) {
    *reason = "matmul update is not accumulator + A[m,k] * B[k,n]";
    return false;
  }
  if (!IsFloat32Buffer(input) || !IsFloat32Buffer(weight)) {
    *reason = "matmul input/weight are not float32 buffers";
    return false;
  }
  if (!FindAndCheckIterVar(block, m_var, kDataPar, m) ||
      !FindAndCheckIterVar(block, n_var, kDataPar, n) ||
      !FindAndCheckIterVar(block, k_var, kCommReduce, k) ||
      !CheckInnermostLoopExtents(block_info, {m, n, k})) {
    *reason = "matmul iter domains or loop extents do not match M/N/K";
    return false;
  }
  if (!HasSinglePointWrite(block, matmul, {m_var, n_var}) || block->reads.size() != 2) {
    *reason = "matmul block read/write regions are not strict point regions";
    return false;
  }
  bool reads_input = false;
  bool reads_weight = false;
  for (const BufferRegion& read : block->reads) {
    reads_input = reads_input || RegionPointMatches(read, input, {m_var, k_var});
    reads_weight = reads_weight || RegionPointMatches(read, weight, {k_var, n_var});
  }
  if (!reads_input || !reads_weight) {
    *reason = "matmul block reads do not match A[m,k] and B[k,n]";
    return false;
  }

  *match = MatmulBlockMatch{&block_info, input, weight, matmul, m_var, n_var, k_var, m, k, n};
  return true;
}

bool MatchBiasAddValue(const PrimExpr& expr, const Buffer& matmul, const Var& m_var,
                       const Var& n_var, const std::vector<Buffer>& param_buffers, int64_t n,
                       Buffer* bias) {
  const auto* add = expr.as<AddNode>();
  if (add == nullptr) {
    return false;
  }
  auto try_match = [&](const PrimExpr& lhs, const PrimExpr& rhs) -> bool {
    Buffer maybe_bias;
    if (!MatchLoad2DFromBuffer(lhs, matmul, m_var, n_var) ||
        !MatchLoad1D(rhs, n_var, &maybe_bias) || !ContainsBuffer(param_buffers, maybe_bias) ||
        !IsFloat32Buffer(maybe_bias) || !ShapeEquals(maybe_bias, {n})) {
      return false;
    }
    *bias = maybe_bias;
    return true;
  };
  return try_match(add->a, add->b) || try_match(add->b, add->a);
}

bool MatchAddBlock(const LinearBlockInfo& block_info, const MatmulBlockMatch& matmul,
                   const std::vector<Buffer>& param_buffers, AddBlockMatch* match,
                   std::string* reason) {
  const SBlockNode* block = block_info.realize->block.get();
  const auto* store = block->body.as<BufferStoreNode>();
  if (store == nullptr || !HasNoStorePredicate(store) || !is_one(block_info.realize->predicate)) {
    *reason = "add block body is not an unpredicated BufferStore";
    return false;
  }
  if (block->init.defined() || block->iter_vars.size() != 2 || !BlockHasOnlyDataParallelIters(block)) {
    *reason = "add block is not a two-axis data-parallel block";
    return false;
  }
  if (store->indices.size() != 2) {
    *reason = "add store is not rank-2";
    return false;
  }
  Var m_var;
  Var n_var;
  if (!AsVar(store->indices[0], &m_var) || !AsVar(store->indices[1], &n_var)) {
    *reason = "add store indices are not block vars";
    return false;
  }
  Buffer result = store->buffer;
  if (!IsFloat32Buffer(result) || !ShapeEquals(result, {matmul.m, matmul.n})) {
    *reason = "add result buffer is not float32 [M,N]";
    return false;
  }
  Buffer bias;
  if (!MatchBiasAddValue(store->value, matmul.matmul, m_var, n_var, param_buffers, matmul.n,
                         &bias)) {
    *reason = "add expression is not matmul_intermediate[m,n] + bias[n]";
    return false;
  }
  if (!FindAndCheckIterVar(block, m_var, kDataPar, matmul.m) ||
      !FindAndCheckIterVar(block, n_var, kDataPar, matmul.n) ||
      !CheckInnermostLoopExtents(block_info, {matmul.m, matmul.n}) ||
      !HasSinglePointWrite(block, result, {m_var, n_var}) || block->reads.size() != 2) {
    *reason = "add iter domains, loops, or write region do not match [M,N]";
    return false;
  }
  bool reads_matmul = false;
  bool reads_bias = false;
  for (const BufferRegion& read : block->reads) {
    reads_matmul = reads_matmul || RegionPointMatches(read, matmul.matmul, {m_var, n_var});
    reads_bias = reads_bias || RegionPointMatches(read, bias, {n_var});
  }
  if (!reads_matmul || !reads_bias) {
    *reason = "add block reads do not match matmul_intermediate[m,n] and bias[n]";
    return false;
  }

  *match = AddBlockMatch{&block_info, bias, result, m_var, n_var};
  return true;
}

bool MatchReluValue(const PrimExpr& expr, const Buffer& add_result, const Var& m_var,
                    const Var& n_var) {
  const auto* max_node = expr.as<MaxNode>();
  if (max_node == nullptr) {
    return false;
  }
  auto try_match = [&](const PrimExpr& lhs, const PrimExpr& rhs) -> bool {
    return MatchLoad2DFromBuffer(lhs, add_result, m_var, n_var) && IsFloat32Zero(rhs);
  };
  return try_match(max_node->a, max_node->b) || try_match(max_node->b, max_node->a);
}

bool MatchReluBlock(const LinearBlockInfo& block_info, const MatmulBlockMatch& matmul,
                    const AddBlockMatch& add, const std::vector<Buffer>& param_buffers,
                    ReluBlockMatch* match, std::string* reason) {
  const SBlockNode* block = block_info.realize->block.get();
  const auto* store = block->body.as<BufferStoreNode>();
  if (store == nullptr || !HasNoStorePredicate(store) || !is_one(block_info.realize->predicate)) {
    *reason = "relu block body is not an unpredicated BufferStore";
    return false;
  }
  if (block->init.defined() || block->iter_vars.size() != 2 || !BlockHasOnlyDataParallelIters(block)) {
    *reason = "relu block is not a two-axis data-parallel block";
    return false;
  }
  if (store->indices.size() != 2) {
    *reason = "relu store is not rank-2";
    return false;
  }
  Var m_var;
  Var n_var;
  if (!AsVar(store->indices[0], &m_var) || !AsVar(store->indices[1], &n_var)) {
    *reason = "relu store indices are not block vars";
    return false;
  }
  Buffer output = store->buffer;
  if (!ContainsBuffer(param_buffers, output) || !IsFloat32Buffer(output) ||
      !ShapeEquals(output, {matmul.m, matmul.n})) {
    *reason = "relu output is not a float32 [M,N] interface buffer";
    return false;
  }
  if (!MatchReluValue(store->value, add.result, m_var, n_var)) {
    *reason = "relu expression is not max(add_result[m,n], 0.0)";
    return false;
  }
  if (!FindAndCheckIterVar(block, m_var, kDataPar, matmul.m) ||
      !FindAndCheckIterVar(block, n_var, kDataPar, matmul.n) ||
      !CheckInnermostLoopExtents(block_info, {matmul.m, matmul.n}) ||
      !HasSinglePointWrite(block, output, {m_var, n_var}) || block->reads.size() != 1 ||
      !RegionPointMatches(block->reads[0], add.result, {m_var, n_var})) {
    *reason = "relu iter domains, loops, or read/write regions do not match [M,N]";
    return false;
  }

  *match = ReluBlockMatch{&block_info, output, m_var, n_var};
  return true;
}

bool AllAllocBuffersAre(const std::vector<Buffer>& alloc_buffers,
                        std::initializer_list<Buffer> expected) {
  if (alloc_buffers.size() != expected.size()) {
    return false;
  }
  for (const Buffer& buffer : alloc_buffers) {
    bool found = false;
    for (const Buffer& expected_buffer : expected) {
      found = found || BufferSame(buffer, expected_buffer);
    }
    if (!found) {
      return false;
    }
  }
  return true;
}

int CountLeafComputeBlocks(const LinearFunctionInfo& info) {
  int count = 0;
  for (const LinearBlockInfo& block_info : info.blocks) {
    const SBlockNode* block = block_info.realize->block.get();
    if (block->body.as<BufferStoreNode>() != nullptr) {
      ++count;
    }
  }
  return count;
}

std::string JoinStrings(const std::vector<std::string>& values) {
  std::string result;
  for (size_t i = 0; i < values.size(); ++i) {
    if (i != 0) {
      result += ", ";
    }
    result += values[i];
  }
  return result;
}

bool ShouldRenameOutputBuffer(const Buffer& output, const Var& param) {
  return Contains(std::string(output->name.c_str()), "T_add_intermediate") ||
         Contains(std::string(output->data->name_hint.c_str()), "T_add_intermediate") ||
         Contains(std::string(param->name_hint.c_str()), "T_add_intermediate") ||
         Contains(std::string(output->name.c_str()), "matmul_intermediate") ||
         Contains(std::string(output->data->name_hint.c_str()), "matmul_intermediate") ||
         Contains(std::string(param->name_hint.c_str()), "matmul_intermediate");
}

std::optional<LinearEpilogueCandidate> GetLinearEpilogueCandidate(const PrimFunc& func,
                                                                  const std::string& func_name,
                                                                  std::string* skip_reason) {
  if (func->params.size() != 4) {
    *skip_reason = "expected exactly 4 PrimFunc params";
    return std::nullopt;
  }

  std::vector<Buffer> param_buffers;
  param_buffers.reserve(4);
  for (const Var& param : func->params) {
    ffi::Optional<Buffer> buffer = func->buffer_map.Get(param);
    if (!buffer.defined()) {
      *skip_reason = "missing buffer_map entry";
      return std::nullopt;
    }
    param_buffers.push_back(buffer.value());
  }

  if (!HasOnlyFloat32Buffers(param_buffers)) {
    *skip_reason = "non-float32 interface buffer";
    return std::nullopt;
  }
  for (const Buffer& buffer : param_buffers) {
    if (!GetConstShape(buffer).has_value()) {
      *skip_reason = "dynamic interface buffer shape";
      return std::nullopt;
    }
  }

  LinearFunctionInfo function_info = LinearFunctionCollector::Collect(func);
  if (function_info.store_outside_block_count != 0) {
    *skip_reason = "found BufferStore outside SBlock";
    return std::nullopt;
  }
  if (function_info.alloc_buffers.empty()) {
    *skip_reason = "missing alloc buffer for matmul intermediate";
    return std::nullopt;
  }
  for (const Buffer& buffer : function_info.alloc_buffers) {
    if (!IsFloat32Buffer(buffer) || !GetConstShape(buffer).has_value()) {
      *skip_reason = "non-float32 or dynamic alloc buffer";
      return std::nullopt;
    }
  }

  std::vector<MatmulBlockMatch> matmul_matches;
  std::vector<std::string> matmul_reasons;
  for (const LinearBlockInfo& block_info : function_info.blocks) {
    MatmulBlockMatch match;
    std::string reason;
    if (MatchMatmulBlock(block_info, param_buffers, function_info.alloc_buffers, &match, &reason)) {
      matmul_matches.push_back(match);
    } else {
      matmul_reasons.push_back(reason);
    }
  }
  if (matmul_matches.empty()) {
    *skip_reason = "no structural matmul block matched";
    return std::nullopt;
  }
  if (matmul_matches.size() != 1) {
    *skip_reason = "multiple structural matmul blocks matched";
    return std::nullopt;
  }
  MatmulBlockMatch matmul = matmul_matches[0];

  std::vector<AddBlockMatch> add_matches;
  for (const LinearBlockInfo& block_info : function_info.blocks) {
    if (block_info.realize == matmul.block->realize) {
      continue;
    }
    AddBlockMatch match;
    std::string reason;
    if (MatchAddBlock(block_info, matmul, param_buffers, &match, &reason)) {
      add_matches.push_back(match);
    }
  }
  if (add_matches.empty()) {
    *skip_reason = "no structural bias-add block matched";
    return std::nullopt;
  }
  if (add_matches.size() != 1) {
    *skip_reason = "multiple structural bias-add blocks matched";
    return std::nullopt;
  }
  AddBlockMatch add = add_matches[0];

  bool add_writes_interface_output = ContainsBuffer(param_buffers, add.result);
  bool add_writes_alloc = ContainsBuffer(function_info.alloc_buffers, add.result);
  if (add_writes_interface_output == add_writes_alloc) {
    *skip_reason = "add result is not uniquely an interface output or alloc intermediate";
    return std::nullopt;
  }

  Buffer output;
  bool has_relu = false;
  if (add_writes_interface_output) {
    output = add.result;
    if (!AllAllocBuffersAre(function_info.alloc_buffers, {matmul.matmul}) ||
        CountLeafComputeBlocks(function_info) != 2) {
      *skip_reason = "no-relu candidate has extra alloc buffers or compute blocks";
      return std::nullopt;
    }
  } else {
    std::vector<ReluBlockMatch> relu_matches;
    for (const LinearBlockInfo& block_info : function_info.blocks) {
      if (block_info.realize == matmul.block->realize || block_info.realize == add.block->realize) {
        continue;
      }
      ReluBlockMatch match;
      std::string reason;
      if (MatchReluBlock(block_info, matmul, add, param_buffers, &match, &reason)) {
        relu_matches.push_back(match);
      }
    }
    if (relu_matches.empty()) {
      *skip_reason = "add writes alloc intermediate but no structural relu block matched";
      return std::nullopt;
    }
    if (relu_matches.size() != 1) {
      *skip_reason = "multiple structural relu blocks matched";
      return std::nullopt;
    }
    has_relu = true;
    output = relu_matches[0].output;
    if (!AllAllocBuffersAre(function_info.alloc_buffers, {matmul.matmul, add.result}) ||
        CountLeafComputeBlocks(function_info) != 3) {
      *skip_reason = "relu candidate has extra alloc buffers or compute blocks";
      return std::nullopt;
    }
  }

  if (!ShapeEquals(matmul.input, {matmul.m, matmul.k}) ||
      !ShapeEquals(matmul.weight, {matmul.k, matmul.n}) ||
      !ShapeEquals(add.bias, {matmul.n}) || !ShapeEquals(output, {matmul.m, matmul.n}) ||
      !ShapeEquals(matmul.matmul, {matmul.m, matmul.n})) {
    *skip_reason = "final interface/intermediate shapes do not match [M,K], [K,N], [N], [M,N]";
    return std::nullopt;
  }
  if (has_relu && !ShapeEquals(add.result, {matmul.m, matmul.n})) {
    *skip_reason = "relu add intermediate shape is not [M,N]";
    return std::nullopt;
  }

  ffi::Array<Var> params;
  params.reserve(func->params.size());
  for (const Var& param : func->params) {
    params.push_back(param);
  }

  ffi::Map<Var, Buffer> buffer_map;
  LinearEpilogueBuffers buffers{matmul.input, matmul.weight, add.bias, output};
  for (size_t i = 0; i < func->params.size(); ++i) {
    Var param = params[i];
    Buffer buffer = param_buffers[i];
    if (BufferSame(buffer, output) && ShouldRenameOutputBuffer(output, param)) {
      Var renamed_param("compute_intermediate", output->data->type_annotation);
      Buffer renamed_output = RenameBufferDataAndName(output, renamed_param, "compute_intermediate");
      params.Set(i, renamed_param);
      param = renamed_param;
      buffer = renamed_output;
      buffers.output = renamed_output;
    }
    buffer_map.Set(param, buffer);
  }

  IntermediateBufferInfo info = IntermediateBufferDetector::Detect(func);
  LOG(INFO) << "FuseHeadEpilogue candidate matched structurally: name=" << func_name
            << ", M=" << matmul.m << ", K=" << matmul.k << ", N=" << matmul.n
            << ", has_relu=" << has_relu
            << ", before_alloc_buffer_count=" << info.alloc_buffer_count;

  return LinearEpilogueCandidate{LinearEpilogueSpec{matmul.m, matmul.k, matmul.n, has_relu},
                                 buffers,
                                 params,
                                 buffer_map,
                                 info};
}

BufferRegion PointRegion(const Buffer& buffer, ffi::Array<PrimExpr> indices) {
  ffi::Array<Range> region;
  region.reserve(indices.size());
  for (const PrimExpr& index : indices) {
    region.push_back(Range::FromMinExtent(index, I64(1)));
  }
  return BufferRegion(buffer, region);
}

SBlockRealize MakeInitBlock(const LinearEpilogueBuffers& buffers,
                            const LinearEpilogueSpec& spec, PrimExpr m, PrimExpr n) {
  Var vm("vm", DataType::Int(64));
  Var vj("vj", DataType::Int(64));
  Stmt body = BufferStore(buffers.output, F32(0.0), {vm, vj});
  SBlock block(/*iter_vars=*/
               {IterVar(Range::FromMinExtent(I64(0), I64(spec.m)), vm, kDataPar),
                IterVar(Range::FromMinExtent(I64(0), I64(spec.n)), vj, kDataPar)},
               /*reads=*/{},
               /*writes=*/{PointRegion(buffers.output, {vm, vj})},
               /*name_hint=*/"init",
               /*body=*/body);
  return SBlockRealize(/*iter_values=*/{m, n}, /*predicate=*/const_true(), block);
}

SBlockRealize MakeUpdateBlock(const LinearEpilogueBuffers& buffers,
                              const LinearEpilogueSpec& spec, PrimExpr m, PrimExpr n,
                              PrimExpr k) {
  Var vm("vm", DataType::Int(64));
  Var vj("vj", DataType::Int(64));
  Var vk("vk", DataType::Int(64));
  PrimExpr value = BufferLoad(buffers.output, {vm, vj}) +
                   BufferLoad(buffers.inputs, {vm, vk}) * BufferLoad(buffers.weight, {vk, vj});
  Stmt body = BufferStore(buffers.output, value, {vm, vj});
  SBlock block(
      /*iter_vars=*/
      {IterVar(Range::FromMinExtent(I64(0), I64(spec.m)), vm, kDataPar),
       IterVar(Range::FromMinExtent(I64(0), I64(spec.n)), vj, kDataPar),
       IterVar(Range::FromMinExtent(I64(0), I64(spec.k)), vk, kCommReduce)},
      /*reads=*/
      {PointRegion(buffers.output, {vm, vj}), PointRegion(buffers.inputs, {vm, vk}),
       PointRegion(buffers.weight, {vk, vj})},
      /*writes=*/{PointRegion(buffers.output, {vm, vj})},
      /*name_hint=*/"update",
      /*body=*/body);
  return SBlockRealize(/*iter_values=*/{m, n, k}, /*predicate=*/const_true(), block);
}

SBlockRealize MakeEpilogueBlock(const LinearEpilogueBuffers& buffers,
                                const LinearEpilogueSpec& spec, PrimExpr m, PrimExpr n) {
  Var vm("vm", DataType::Int(64));
  Var vj("vj", DataType::Int(64));
  PrimExpr value = BufferLoad(buffers.output, {vm, vj}) + BufferLoad(buffers.bias, {vj});
  if (spec.has_relu) {
    value = max(value, F32(0.0));
  }
  Stmt body = BufferStore(buffers.output, value, {vm, vj});
  SBlock block(/*iter_vars=*/
               {IterVar(Range::FromMinExtent(I64(0), I64(spec.m)), vm, kDataPar),
                IterVar(Range::FromMinExtent(I64(0), I64(spec.n)), vj, kDataPar)},
               /*reads=*/
               {PointRegion(buffers.output, {vm, vj}), PointRegion(buffers.bias, {vj})},
               /*writes=*/{PointRegion(buffers.output, {vm, vj})},
               /*name_hint=*/"epilogue",
               /*body=*/body);
  return SBlockRealize(/*iter_values=*/{m, n}, /*predicate=*/const_true(), block);
}

ForKind KLoopKind(const LinearEpilogueSpec& spec) {
  return spec.k == 7 ? ForKind::kUnrolled : ForKind::kSerial;
}

Stmt MakeNLoopNest(const LinearEpilogueBuffers& buffers, const LinearEpilogueSpec& spec,
                   PrimExpr m) {
  if (spec.n % 16 == 0) {
    Var jo("jo", DataType::Int(64));

    Var ji_init("ji", DataType::Int(64));
    PrimExpr n_init = jo * I64(16) + ji_init;
    Stmt init_loop = For(ji_init, I64(0), I64(16), ForKind::kVectorized,
                         MakeInitBlock(buffers, spec, m, n_init));

    Var k("k", DataType::Int(64));
    Var ji_update("ji", DataType::Int(64));
    PrimExpr n_update = jo * I64(16) + ji_update;
    Stmt update_ji_loop =
        For(ji_update, I64(0), I64(16), ForKind::kVectorized,
            MakeUpdateBlock(buffers, spec, m, n_update, k));
    Stmt update_k_loop = For(k, I64(0), I64(spec.k), KLoopKind(spec), std::move(update_ji_loop));

    Var ji_epilogue("ji", DataType::Int(64));
    PrimExpr n_epilogue = jo * I64(16) + ji_epilogue;
    Stmt epilogue_loop = For(ji_epilogue, I64(0), I64(16), ForKind::kVectorized,
                             MakeEpilogueBlock(buffers, spec, m, n_epilogue));

    return For(jo, I64(0), I64(spec.n / 16), ForKind::kSerial,
               SeqStmt({init_loop, update_k_loop, epilogue_loop}));
  }

  Var n("n", DataType::Int(64));
  Stmt init = MakeInitBlock(buffers, spec, m, n);
  Var k("k", DataType::Int(64));
  Stmt update = For(k, I64(0), I64(spec.k), KLoopKind(spec),
                    MakeUpdateBlock(buffers, spec, m, n, k));
  Stmt epilogue = MakeEpilogueBlock(buffers, spec, m, n);
  return For(n, I64(0), I64(spec.n), ForKind::kSerial, SeqStmt({init, update, epilogue}));
}

PrimFunc MakeFullyFusedLinearEpiloguePrimFunc(const PrimFunc& func,
                                              const LinearEpilogueCandidate& candidate) {
  Stmt body;
  if (candidate.spec.m == 1) {
    body = MakeNLoopNest(candidate.buffers, candidate.spec, I64(0));
  } else {
    Var m("m", DataType::Int(64));
    body = For(m, I64(0), I64(candidate.spec.m), ForKind::kSerial,
               MakeNLoopNest(candidate.buffers, candidate.spec, m));
  }

  return PrimFunc(candidate.params, body, func->ret_type, candidate.buffer_map, func->attrs,
                  func->span);
}

}  // namespace

namespace transform {

Pass FuseHeadEpilogue() {
  auto pass_func = [](IRModule mod, PassContext ctx) {
    FuseLinearEpilogueStats stats;
    ffi::Map<GlobalVar, BaseFunc> functions;
    bool made_change = false;

    for (const auto& kv : mod->functions) {
      BaseFunc base_func = kv.second;
      if (auto func = base_func.as<PrimFunc>()) {
        ++stats.visited_primfunc_count;
        std::string func_name(kv.first->name_hint.c_str());

        IntermediateBufferInfo info_before = IntermediateBufferDetector::Detect(func.value());
        stats.has_matmul_intermediate =
            stats.has_matmul_intermediate || info_before.has_matmul_intermediate;
        stats.has_T_add_intermediate =
            stats.has_T_add_intermediate || info_before.has_T_add_intermediate;

        std::string skip_reason;
        std::optional<LinearEpilogueCandidate> candidate =
            GetLinearEpilogueCandidate(func.value(), func_name, &skip_reason);
        if (!candidate.has_value()) {
          ++stats.skipped_function_count;
          LOG(INFO) << "FuseHeadEpilogue skip: name=" << func_name << ", reason=" << skip_reason
                    << ", before_alloc_buffer_count=" << info_before.alloc_buffer_count
                    << ", before_has_matmul_intermediate="
                    << info_before.has_matmul_intermediate
                    << ", before_has_T_add_intermediate="
                    << info_before.has_T_add_intermediate;
          functions.Set(kv.first, base_func);
          continue;
        }

        ++stats.matched_candidate_count;
        PrimFunc rewritten = MakeFullyFusedLinearEpiloguePrimFunc(func.value(), candidate.value());
        IntermediateBufferInfo info_after = IntermediateBufferDetector::Detect(rewritten);
        stats.after_has_matmul_intermediate =
            stats.after_has_matmul_intermediate || info_after.has_matmul_intermediate;
        stats.after_has_T_add_intermediate =
            stats.after_has_T_add_intermediate || info_after.has_T_add_intermediate;

        ++stats.rewritten_function_count;
        stats.rewritten_function_names.push_back(func_name);
        made_change = true;
        base_func = rewritten;

        LOG(INFO) << "FuseHeadEpilogue rewrite: name=" << func_name
                  << ", M=" << candidate->spec.m << ", K=" << candidate->spec.k
                  << ", N=" << candidate->spec.n << ", has_relu=" << candidate->spec.has_relu
                  << ", before_alloc_buffer_count=" << info_before.alloc_buffer_count
                  << ", after_alloc_buffer_count=" << info_after.alloc_buffer_count
                  << ", before_has_matmul_intermediate="
                  << info_before.has_matmul_intermediate
                  << ", before_has_T_add_intermediate="
                  << info_before.has_T_add_intermediate
                  << ", after_has_matmul_intermediate=" << info_after.has_matmul_intermediate
                  << ", after_has_T_add_intermediate=" << info_after.has_T_add_intermediate;
      }
      functions.Set(kv.first, base_func);
    }

    stats.skipped_function_count = stats.visited_primfunc_count - stats.rewritten_function_count;
    LOG(INFO) << "FuseHeadEpilogue summary: visited_primfunc_count="
              << stats.visited_primfunc_count
              << ", matched_candidate_count=" << stats.matched_candidate_count
              << ", rewritten_function_count=" << stats.rewritten_function_count
              << ", skipped_function_count=" << stats.skipped_function_count
              << ", before_has_matmul_intermediate=" << stats.has_matmul_intermediate
              << ", before_has_T_add_intermediate=" << stats.has_T_add_intermediate
              << ", after_has_matmul_intermediate=" << stats.after_has_matmul_intermediate
              << ", after_has_T_add_intermediate=" << stats.after_has_T_add_intermediate
              << ", rewritten_function_names=[" << JoinStrings(stats.rewritten_function_names)
              << "]";
    if (made_change) {
      mod.CopyOnWrite()->functions = std::move(functions);
    }
    return mod;
  };

  return tvm::transform::CreateModulePass(pass_func, 0, "s_tir.FuseHeadEpilogue", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("s_tir.transform.FuseHeadEpilogue", FuseHeadEpilogue);
}

}  // namespace transform

}  // namespace s_tir
}  // namespace tvm
