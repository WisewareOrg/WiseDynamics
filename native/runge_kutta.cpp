// An explicit Runge-Kutta integrator for Basilisk's DynamicObject that allocates nothing per step.
//
// It does the floating-point operations of Basilisk's svIntegratorRungeKutta<N>, in the same order
// for every state element, so a run is bit-identical to one with Basilisk's integrator: each stage
// sets the states to x0, sets each derivative to the first nonzero a_ij * k_j with each later nonzero
// term added in j order, and propagates through DynParamManager::propagateStateVector, which adds
// derivative * h to each state. It holds each state's x0, k_j and increment in matrices sized once.
// ADR 0004 rev 1 records why WiseDynamics compiles it.
//
// It reads Basilisk's classes directly, so it is built against the headers of the exact Basilisk
// build it links, whose source revision wd_basilisk_revision gives; wd_abi gives Basilisk's own
// description of the build facts this library was compiled with, for Python to compare with the ones
// Basilisk records.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <vector>

#include <Eigen/Dense>

#include "architecture/utilities/bskAbiDescriptor.h"
#include "simulation/dynamics/_GeneralModuleFiles/dynamicObject.h"
#include "simulation/dynamics/_GeneralModuleFiles/stateData.h"
#include "simulation/dynamics/_GeneralModuleFiles/stateVecIntegrator.h"

namespace wise_dynamics {

namespace {

// Whether a coefficient is zero, as `== 0` says it, which -Wfloat-equal refuses to read: false for a NaN, true for -0.
bool isZero(double value) {
    return std::fabs(value) <= 0.0;
}

// Row i of the row-major stages x stages `a`: its i coefficients below the diagonal, the only ones an explicit
// method reads. Each row starts `stages` values after the last, reached by stepping the pointer. Room for the rows
// is reserved before any value is read, so a stage count past what a vector holds throws std::length_error first.
std::vector<std::vector<double>> rowsBelowDiagonal(const double* a, std::size_t stages) {
    std::vector<std::vector<double>> rows;
    rows.reserve(stages);
    for (std::size_t row = 0; row < stages; row++) {
        rows.emplace_back(a, a + row);
        a += stages;
    }
    return rows;
}

}  // namespace

class RungeKutta : public StateVecIntegrator {
  public:
    // The integrator of the `stageCount`-stage tableau: `matrix` row-major stageCount x stageCount, `weights` and
    // `nodes` of stageCount each.
    RungeKutta(DynamicObject* dynamics,
               std::size_t stageCount,
               const double* matrix,
               const double* weights,
               const double* nodes)
        : StateVecIntegrator(dynamics),
          stages(stageCount),
          a(rowsBelowDiagonal(matrix, stageCount)),
          b(weights, weights + stageCount),
          c(nodes, nodes + stageCount) {}

    // The states are registered when the simulation initialises, before the first step, so the
    // slots are bound once, at the first step.
    void integrate(double currentTime, double timeStep) override {
        if (slots.empty())
            bind();
        for (auto& slot : slots)
            slot.x0 = slot.data->getStateReference();
        for (std::size_t stage = 0; stage < stages; stage++) {
            propagate(timeStep, a[stage], stage);
            for (auto* dynamics : dynPtrs)
                dynamics->equationsOfMotion(currentTime + c[stage] * timeStep, timeStep);
            for (auto& slot : slots)
                slot.k[stage] = slot.data->getStateDerivReference();
        }
        propagate(timeStep, b, stages);
    }

  private:
    struct Slot {
        StateData* data = nullptr;
        Eigen::MatrixXd x0;
        std::vector<Eigen::MatrixXd> k;
        Eigen::MatrixXd increment;
    };

    void bind() {
        for (auto* dynamics : dynPtrs) {
            for (auto& entry : dynamics->dynManager.stateContainer.stateMap) {
                StateData* data = entry.second.get();
                slots.push_back({data, data->getStateReference(),
                                 std::vector<Eigen::MatrixXd>(stages, data->getStateDerivReference()),
                                 data->getStateDerivReference()});
            }
        }
    }

    // Sets every state to x0 + h * sum_j coefficients[j] * k_j over j < count, as
    // svIntegratorRungeKutta::propagateStateWithKVectors does, and to x0 when every coefficient is 0.
    void propagate(double timeStep, const std::vector<double>& coefficients, std::size_t count) {
        bool any = false;
        for (std::size_t j = 0; j < count; j++)
            any = any || !isZero(coefficients[j]);
        for (auto& slot : slots) {
            slot.data->setState(slot.x0);
            if (!any)
                continue;
            bool first = true;
            for (std::size_t j = 0; j < count; j++) {
                if (isZero(coefficients[j]))
                    continue;
                if (first)
                    slot.increment.noalias() = slot.k[j] * coefficients[j];
                else
                    slot.increment.noalias() += slot.k[j] * coefficients[j];
                first = false;
            }
            slot.data->setDerivative(slot.increment);
        }
        if (!any)
            return;
        for (auto* dynamics : dynPtrs)
            dynamics->dynManager.propagateStateVector(timeStep);
    }

    const std::size_t stages;
    const std::vector<std::vector<double>> a;
    const std::vector<double> b, c;
    std::vector<Slot> slots;
};

namespace {

// Room for the description of the build facts, its terminating null included.
using AbiJson = std::array<char, 1024>;

// Basilisk's own description of the build facts this library is compiled with, as JSON keyed by the
// dotted keys of Basilisk.getBuildInfo()["abi"], each the fact Basilisk records there. Written into a fixed array,
// so it allocates nothing; a description longer than the array is cut short, its closing brace with it, so the
// reader refuses it.
AbiJson abiJson() {
    const bsk::abi::CxxAbiInfo info = bsk::abi::createCxxAbiInfo();
    AbiJson json{};
    static_cast<void>(std::snprintf(
        json.data(), json.size(),
        "{"
        "\"target.architecture\": \"%s\", "
        "\"target.instructionSet\": \"%s\", "
        "\"build.assertionsDisabled\": %d, "
        "\"cxx.standardLibrary.useCxx11Abi\": %lld, "
        "\"cxx.layoutCanaries.stdStringSize\": %zu, "
        "\"cxx.layoutCanaries.stdVectorIntSize\": %zu, "
        "\"cxx.layoutCanaries.sysModelSize\": %zu, "
        "\"cxx.layoutCanaries.sysModelAlignment\": %zu, "
        "\"dependencies.eigen.version\": \"%d.%d.%d\", "
        "\"dependencies.eigen.vectorization\": \"%s\", "
        "\"dependencies.eigen.maxAlignBytes\": %lld, "
        "\"dependencies.eigen.maxStaticAlignBytes\": %lld, "
        "\"dependencies.eigen.vectorXdSize\": %zu, "
        "\"dependencies.eigen.matrix3dSize\": %zu}",
        info.targetArchitecture, info.instructionSet, static_cast<int>(info.assertionsDisabled),
        info.libstdcxxUseCxx11Abi, info.stdStringSize, info.stdVectorIntSize, info.sysModelSize, info.sysModelAlignment,
        EIGEN_WORLD_VERSION, EIGEN_MAJOR_VERSION, EIGEN_MINOR_VERSION, info.eigenVectorization, info.eigenMaxAlignBytes,
        info.eigenMaxStaticAlignBytes, info.eigenVectorXdSize, info.eigenMatrix3dSize));
    return json;
}

// The description, written when the library is loaded.
const AbiJson abiDescription = abiJson();

}  // namespace

}  // namespace wise_dynamics

extern "C" {

// Gives `dynamics` an integrator of the `stages`-stage tableau (a row-major stages x stages, b and c
// of stages each), which `dynamics` then owns, and returns it. Returns nullptr when an argument is
// null or `stages` is 0, when the tableau cannot be built (a stage count past what a vector holds, or
// no memory for it), and when `dynamics` refuses and deletes the integrator, as one synced to
// another's integration does.
__attribute__((visibility("default"))) void* wd_install_runge_kutta(void* dynamics,
                                                                    std::size_t stages,
                                                                    const double* a,
                                                                    const double* b,
                                                                    const double* c) noexcept {
    if (dynamics == nullptr || a == nullptr || b == nullptr || c == nullptr || stages == 0)
        return nullptr;
    try {
        auto* owner = static_cast<DynamicObject*>(dynamics);
        auto made = std::make_unique<wise_dynamics::RungeKutta>(owner, stages, a, b, c);
        wise_dynamics::RungeKutta* integrator = made.release();
        owner->setIntegrator(integrator);
        return owner->integrator == integrator ? integrator : nullptr;
    } catch (...) {
        return nullptr;
    }
}

// Whether `dynamics` integrates with this library's integrator; a null address, a null integrator and
// another integrator's object all answer false.
__attribute__((visibility("default"))) bool wd_integrates_here(void* dynamics) noexcept {
    if (dynamics == nullptr)
        return false;
    return dynamic_cast<wise_dynamics::RungeKutta*>(static_cast<DynamicObject*>(dynamics)->integrator) != nullptr;
}

// The source revision of the Basilisk this library was built against.
__attribute__((visibility("default"))) const char* wd_basilisk_revision() noexcept {
    return WD_BASILISK_REVISION;
}

// Basilisk's description of this library's build facts, as `abiJson` gives it; the string lives as long as
// the library.
__attribute__((visibility("default"))) const char* wd_abi() noexcept {
    return wise_dynamics::abiDescription.data();
}
}
