/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "DecompositionPatterns.h"
#include "PassDetails.h"
#include "cudaq/Optimizer/Builder/CompilerNames.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeInterfaces.h"
#include "cudaq/Optimizer/Transforms/Passes.h"
#include "mlir/Support/LLVM.h"

namespace cudaq::opt {
#define GEN_PASS_DEF_MULTICONTROLDECOMPOSITION
#include "cudaq/Optimizer/Transforms/Passes.h.inc"
} // namespace cudaq::opt

using namespace mlir;

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

static Operation *createOperator(Location loc, StringRef name,
                                 ValueRange parameters,
                                 MutableArrayRef<Value> controls,
                                 MutableArrayRef<Value> targets,
                                 OpBuilder &builder) {
  StringAttr nameAttr = builder.getStringAttr(name);
  SmallVector<Value> operands(parameters);
  operands.append(controls.begin(), controls.end());
  operands.append(targets.begin(), targets.end());
  auto segmentSizes = builder.getDenseI32ArrayAttr(
      {static_cast<std::int32_t>(parameters.size()),
       static_cast<std::int32_t>(controls.size()),
       static_cast<std::int32_t>(targets.size())});

  OperationState state(loc, nameAttr);
  state.addOperands(operands);
  state.addTypes(cudaq::quake::getWireResultTypes(controls, targets));
  state.addAttribute(cudaq::runtime::operandSegmentSizes, segmentSizes);
  Operation *createdOp = builder.create(state);
  cudaq::quake::threadWireResults(
      cast<cudaq::quake::OperatorInterface>(createdOp), controls, targets);
  return createdOp;
}

//===----------------------------------------------------------------------===//
// Decomposer
//===----------------------------------------------------------------------===//

namespace {

class Decomposer {
public:
  Decomposer(func::FuncOp func, bool decomposeCCXCCZ)
      : decomposeCCXCCZ(decomposeCCXCCZ), builder(func) {
    entryBlock = &(*func.getBody().begin());
  }

  LogicalResult v_decomposition(cudaq::quake::OperatorInterface op);

private:
  LogicalResult extractControls(cudaq::quake::OperatorInterface op,
                                SmallVectorImpl<Value> &newControls,
                                SmallVectorImpl<bool> &negatedControls);

  /// Returns a view into \p allocatedRefAncillas, and allocates additional
  /// ref ancillas if required
  MutableArrayRef<Value> getRefAncillas(Location loc, std::size_t numAncillas);

  SmallVector<Value> createWireAncillas(Location loc, std::size_t numAncillas);

  void emitCCXCCZ(Location loc, bool isX, MutableArrayRef<Value> controls,
                  Value &target, DenseBoolArrayAttr negatedControls = {},
                  bool isAdj = false);

  bool decomposeCCXCCZ;
  OpBuilder builder;
  Block *entryBlock;
  SmallVector<Value> allocatedRefAncillas;
};

} // namespace

LogicalResult
Decomposer::extractControls(cudaq::quake::OperatorInterface op,
                            SmallVectorImpl<Value> &newControls,
                            SmallVectorImpl<bool> &negatedControls) {
  auto negControls = op.getNegatedControls();
  for (auto [index, control] : llvm::enumerate(op.getControls())) {
    std::size_t size = 1;
    Type controlTy = control.getType();
    if (isa<cudaq::quake::RefType, cudaq::quake::WireType>(controlTy)) {
      newControls.push_back(control);
    } else if (auto veq = dyn_cast<cudaq::quake::VeqType>(controlTy)) {
      if (!veq.hasSpecifiedSize())
        return failure();
      size = veq.getSize();
      for (std::size_t i = 0; i < size; ++i)
        newControls.push_back(cudaq::quake::ExtractRefOp::create(
            builder, op.getLoc(), control, i));
    } else
      return failure();
    if (negControls)
      negatedControls.append(size, (*negControls)[index]);
  }
  return success();
}

/// Reuse cached reference ancillas, allocating more as needed.
MutableArrayRef<Value> Decomposer::getRefAncillas(Location loc,
                                                  std::size_t numAncillas) {
  OpBuilder::InsertionGuard g(builder);
  builder.setInsertionPointToStart(entryBlock);
  for (std::size_t i = allocatedRefAncillas.size(); i < numAncillas; ++i) {
    allocatedRefAncillas.push_back(cudaq::quake::AllocaOp::create(
        builder, loc, cudaq::quake::RefType::get(builder.getContext())));
  }

  return MutableArrayRef<Value>{allocatedRefAncillas}.take_front(numAncillas);
}

/// Create fresh `!quake.wire` ancillas on each call for gates with wire
/// operands or mixed wire/ref operands.
SmallVector<Value> Decomposer::createWireAncillas(Location loc,
                                                  std::size_t numAncillas) {
  SmallVector<Value> ancillas;
  auto wireTy = cudaq::quake::WireType::get(builder.getContext());
  for (std::size_t i = 0; i < numAncillas; ++i) {
    ancillas.push_back(cudaq::quake::NullWireOp::create(builder, loc, wireTy));
  }
  return ancillas;
}

/// Emit CCX/CCZ directly, expanding into H, T and CX gates when requested.
/// Every primitive threads its wire results through the original operand slots.
void Decomposer::emitCCXCCZ(Location loc, bool isX,
                            MutableArrayRef<Value> controls, Value &target,
                            DenseBoolArrayAttr negatedControls, bool isAdj) {
  using namespace cudaq::quake;
  if (!decomposeCCXCCZ) {
    auto adj = isAdj ? builder.getUnitAttr() : UnitAttr{};
    if (isX)
      createAndThreadGate<XOp>(builder, loc, adj, {}, controls, target,
                               negatedControls);
    else
      createAndThreadGate<ZOp>(builder, loc, adj, {}, controls, target,
                               negatedControls);
    return;
  }

  if (isX)
    cudaq::emitCCXDecomposition(builder, loc, controls, target, negatedControls,
                                /*decomposeCCZ=*/true);
  else
    cudaq::emitCCZDecomposition(builder, loc, controls, target,
                                negatedControls);
}

/// The decomposition happens in 3 stages:
/// 1. ancilla preparation
/// 2. apply original gate
/// 3. ancilla restoration
LogicalResult Decomposer::v_decomposition(cudaq::quake::OperatorInterface op) {
  // validate and count controls before creating `extract_ref` operations
  // valid controls are ones that
  // - are !quake.{wire,ref} type
  // - are !quake.veq<> type with static size
  std::size_t numDecomposableCtrls = 0;
  for (Value control : op.getControls()) {
    Type controlTy = control.getType();
    if (isa<cudaq::quake::RefType, cudaq::quake::WireType>(controlTy))
      ++numDecomposableCtrls;
    else if (auto veq = dyn_cast<cudaq::quake::VeqType>(controlTy)) {
      if (!veq.hasSpecifiedSize())
        return failure();
      numDecomposableCtrls += veq.getSize();
    } else
      return failure();
  }

  // We only decompose operations with multiple controls.
  if (numDecomposableCtrls <= 1)
    return failure();

  // Leave CCX and CCZ for later decomposition
  if (numDecomposableCtrls == 2 &&
      isa<cudaq::quake::XOp, cudaq::quake::ZOp>(op) && !decomposeCCXCCZ)
    return failure();

  builder.setInsertionPoint(op);
  // First, we need to extract controls from any `veq` that might been used as
  // a control for this operation.
  SmallVector<Value> controls;
  SmallVector<bool> negatedControls;
  if (failed(extractControls(op, controls, negatedControls)))
    return failure();

  // Operator info
  Location loc = op->getLoc();
  StringRef name = op->getName().getStringRef();
  ValueRange parameters = op.getParameters();
  auto originalTargets = op.getTargets();
  SmallVector<Value> targets(originalTargets.begin(), originalTargets.end());
  bool operandsAreRefOnly = isAllReferences(op);

  // Two-control X/Z gates need no ancillas: expand them directly.
  if (numDecomposableCtrls == 2 &&
      isa<cudaq::quake::XOp, cudaq::quake::ZOp>(op)) {
    emitCCXCCZ(loc, isa<cudaq::quake::XOp>(op), controls, targets.front(),
               op.getNegatedControls()
                   ? builder.getDenseBoolArrayAttr(negatedControls)
                   : DenseBoolArrayAttr{},
               op.isAdj());
    auto finalWires = cudaq::quake::getWireValues(controls, targets);
    for (auto [oldWire, finalWire] : llvm::zip_equal(op.getWires(), finalWires))
      oldWire.replaceAllUsesWith(finalWire);
    return success();
  }

  // Ancilla allocation
  MutableArrayRef<Value> ancillas;
  SmallVector<Value> wireAncillas;

  // Leave two controls on X and Z for the gate-basis decomposition pass.
  // Reduce other gates to one control.
  std::size_t requiredAncillas = isa<cudaq::quake::XOp, cudaq::quake::ZOp>(op)
                                     ? controls.size() - 2
                                     : controls.size() - 1;

  if (operandsAreRefOnly) {
    ancillas = getRefAncillas(loc, requiredAncillas);
  } else {
    wireAncillas = createWireAncillas(loc, requiredAncillas);
    ancillas = MutableArrayRef<Value>{wireAncillas.data(), wireAncillas.size()};
  }

  // 1. Ancilla preparation
  SmallVector<Value, 2> cs = {controls[0], controls[1]};
  Value targetAncilla = ancillas[0];

  // special case for setting the first ancilla where we use the first two
  // controls
  auto setFirstAncilla = [&](Value &ancilla) -> void {
    emitCCXCCZ(
        loc, /*isX=*/true, MutableArrayRef<Value>(controls.data(), 2), ancilla,
        !negatedControls.empty() && (negatedControls[0] || negatedControls[1])
            ? builder.getDenseBoolArrayAttr(
                  {negatedControls[0], negatedControls[1]})
            : mlir::DenseBoolArrayAttr());
  };

  auto setNthAncilla = [&](std::size_t n) {
    // to set the n^th ancilla, we need to use the previous ancilla and (n+1)^th
    // control
    std::size_t controlAncillaIdx = n - 1;
    std::size_t controlIdx = n + 1;

    cs = {controls[controlIdx], ancillas[controlAncillaIdx]};
    targetAncilla = ancillas[n];
    emitCCXCCZ(loc, /*isX=*/true, cs, targetAncilla,
               !negatedControls.empty() && negatedControls[controlIdx]
                   ? builder.getDenseBoolArrayAttr({true, false})
                   : mlir::DenseBoolArrayAttr());

    // update control and ancilla values; for ref semantics, these are
    // effectively no-ops
    controls[controlIdx] = cs[0];
    ancillas[controlAncillaIdx] = cs[1];
    ancillas[n] = targetAncilla;
  };

  setFirstAncilla(ancillas[0]);

  // handle intermediate controls past the first 2
  for (std::size_t aIdx = 1; aIdx < ancillas.size(); ++aIdx) {
    setNthAncilla(aIdx);
  }

  // 2. Compute output
  if (!isa<cudaq::quake::XOp, cudaq::quake::ZOp>(op)) {
    auto *out = createOperator(loc, name, parameters, ancillas.back(), targets,
                               builder);
    if (op.isAdj())
      out->setAttr("is_adj", builder.getUnitAttr());
  } else {
    cs = {controls.back(), ancillas.back()};
    emitCCXCCZ(loc, isa<cudaq::quake::XOp>(op), cs, targets.front(),
               !negatedControls.empty() && negatedControls.back()
                   ? builder.getDenseBoolArrayAttr({true, false})
                   : DenseBoolArrayAttr{},
               op.isAdj());

    // Update wire semantics handles for this created gate since we passed
    // in copies for the controls and not mutable references
    if (!operandsAreRefOnly) {
      controls.back() = cs[0];
      ancillas.back() = cs[1];
    }
  }

  // 3. Ancilla restoration
  // Replay the Toffolis in reverse to restore each ancilla to |0>
  for (std::size_t aIdx = ancillas.size() - 1; aIdx > 0; --aIdx) {
    setNthAncilla(aIdx);
  }
  // restore first ancilla
  setFirstAncilla(ancillas[0]);

  // Sink the final ancilla wires and forward the final control and target wires
  // to the original gate's users.
  if (!operandsAreRefOnly) {
    for (Value ancilla : ancillas)
      cudaq::quake::SinkOp::create(builder, loc, ancilla);

    auto finalWires = cudaq::quake::getWireValues(controls, targets);
    for (auto [oldWire, finalWire] : llvm::zip_equal(op.getWires(), finalWires))
      oldWire.replaceAllUsesWith(finalWire);
  }

  return success();
}

//===----------------------------------------------------------------------===//
// Pass implementation
//===----------------------------------------------------------------------===//
namespace {
struct Decomposition
    : public cudaq::opt::impl::MultiControlDecompositionBase<Decomposition> {
  using MultiControlDecompositionBase::MultiControlDecompositionBase;

  void runOnOperation() override {
    func::FuncOp func = getOperation();

    if (func.isExternal())
      return;

    Decomposer decomposer(func, decomposeCCXCCZ);
    func.walk([&](cudaq::quake::OperatorInterface op) {
      if (failed(decomposer.v_decomposition(op)))
        return;
      op.erase();
    });
  }
};
} // namespace
