// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Declarative baseline for the reachable public Zig module surface.
//!
//! Source paths are repository-relative declaration owners. A namespace is
//! listed once per import surface even when several surfaces reach the same
//! source file.

const std = @import("std");

pub const Surface = enum {
    zynum,
    zynum_blas,
    zynum_dot_blas,
};

pub const NamespaceRole = enum {
    root,
    lapack,
    sparse,
    explicit,
    real_panels,
    execution,
    dense,
    factorization,
    grid,
    spectral,
    fft,
    poisson,
    eigensolver,
    patterns,
    types,
    runtime,
    api,
    api_views,
    api_aliasing,
    api_operations,
};

pub const NamespaceId = enum {
    zynum,
    zynum_lapack,
    zynum_sparse,
    zynum_explicit,
    zynum_real_panels,
    zynum_execution,
    zynum_dense,
    zynum_factorization,
    zynum_grid,
    zynum_spectral,
    zynum_fft,
    zynum_poisson,
    zynum_eigensolver,
    zynum_patterns,
    zynum_types,
    zynum_runtime,
    zynum_api,
    zynum_api_views,
    zynum_api_aliasing,
    zynum_api_operations,
    zynum_blas,
    zynum_blas_types,
    zynum_blas_runtime,
    zynum_blas_api,
    zynum_blas_api_views,
    zynum_blas_api_aliasing,
    zynum_blas_api_operations,
    zynum_dot_blas,
    zynum_dot_blas_types,
    zynum_dot_blas_runtime,
    zynum_dot_blas_api,
    zynum_dot_blas_api_views,
    zynum_dot_blas_api_aliasing,
    zynum_dot_blas_api_operations,
};

pub const ForwardingClass = enum {
    declaration_owner,
    compatibility_facade,
    module_facade,
    namespace_alias,
    transitive_namespace_alias,
    api_facade,
    direct_namespace_import,
};

pub const NominalModuleInstance = enum {
    top_level_package,
    standalone_blas_module,
};

pub const Namespace = struct {
    id: NamespaceId,
    surface: Surface,
    role: NamespaceRole,
    namespace_path: []const u8,
    owner_namespace: []const u8,
    source_path: []const u8,
    nominal_module_instance: NominalModuleInstance,
    forwarding_path: []const u8,
    forwarding_class: ForwardingClass,
    public_declarations: []const []const u8,
};

pub const ClosureKind = enum {
    return_type,
    error_union_payload,
    parameter_type,
    public_absence,
};

pub const Visibility = enum {
    public,
    internal_public,
    lexical_private,
    absent,
};

pub const SignatureClosure = struct {
    surface: Surface,
    declaration_path: []const u8,
    kind: ClosureKind,
    signature_fragment: []const u8,
    type_owner_namespace: []const u8,
    source_path: []const u8,
    forwarding_path: []const u8,
    visibility: Visibility,
};

pub const DeclarationKind = enum {
    namespace,
    type_alias,
    nominal_type,
    error_set,
    constant,
    function,
    generic_function,
};

pub const OwnerDeclaration = struct {
    owner_namespace: []const u8,
    declaration_name: []const u8,
    source_path: []const u8,
    kind: DeclarationKind,
    raw_signature: []const u8,
    semantics: []const u8,
};

pub const FacadeForwardingClass = enum {
    namespace_alias,
    type_alias,
    function_alias,
};

pub const FacadeForwarding = struct {
    surface: Surface,
    namespace_path: []const u8,
    declaration_name: []const u8,
    canonical_owner_namespace: []const u8,
    canonical_declaration_name: []const u8,
    class: FacadeForwardingClass,
};

pub const ModuleInstanceRelation = struct {
    left_surface: Surface,
    right_surface: Surface,
    coimport_supported: bool,
    nominal_types_equal: bool,
    nominal_signature_types_equal: bool,
    recorded_type_names_equal: bool,
    error_sets_structurally_equal: bool,
    relation: []const u8,
};

pub const root_declarations: []const []const u8 = &.{
    "types",
    "runtime",
    "api",
    "BlasInt",
    "ComplexF32",
    "ComplexF64",
    "BlasError",
    "Error",
    "MatrixTransform",
    "MatrixOperation",
    "ConstVector",
    "Vector",
    "ConstMatrix",
    "Matrix",
    "constVector",
    "vector",
    "constMatrix",
    "matrix",
    "swapVectors",
    "copyVector",
    "scaleVector",
    "scaleVectorInto",
    "addScaledVector",
    "addScaledVectorInto",
    "combineVectors",
    "combineVectorsInto",
    "dotProduct",
    "conjugatedDotProduct",
    "euclideanNorm",
    "matrixVectorMultiplyWorkspaceLength",
    "matrixVectorMultiply",
    "matrixVectorMultiplyWithWorkspace",
    "matrixMultiplyWorkspaceLength",
    "matrixMultiply",
    "matrixMultiplyWithWorkspace",
};

pub const zynum_root_declarations: []const []const u8 = &.{
    "blas",
    "lapack",
    "sparse",
    "types",
    "runtime",
    "api",
    "explicit",
    "execution",
    "dense",
    "grid",
    "spectral",
    "fft",
    "poisson",
    "eigensolver",
    "patterns",
    "BlasInt",
    "ComplexF32",
    "ComplexF64",
    "BlasError",
    "Error",
    "MatrixTransform",
    "MatrixOperation",
    "ConstVector",
    "Vector",
    "ConstMatrix",
    "Matrix",
    "constVector",
    "vector",
    "constMatrix",
    "matrix",
    "swapVectors",
    "copyVector",
    "scaleVector",
    "scaleVectorInto",
    "addScaledVector",
    "addScaledVectorInto",
    "combineVectors",
    "combineVectorsInto",
    "dotProduct",
    "conjugatedDotProduct",
    "euclideanNorm",
    "matrixVectorMultiplyWorkspaceLength",
    "matrixVectorMultiply",
    "matrixVectorMultiplyWithWorkspace",
    "matrixMultiplyWorkspaceLength",
    "matrixMultiply",
    "matrixMultiplyWithWorkspace",
};

const execution_declarations: []const []const u8 = &.{
    "SerialResources",
    "ConcurrentResources",
    "Context",
    "CallReport",
};

const dense_declarations: []const []const u8 = &.{
    "ComplexF32",
    "ComplexF64",
    "MatrixTransform",
    "MatrixOperation",
    "ConstMatrix",
    "Matrix",
    "ConstColumnMajorMatrix",
    "ColumnMajorMatrix",
    "constMatrix",
    "matrix",
    "MatrixProductF64",
    "MatrixProductC128",
    "matrixMultiplyF64NN",
    "matrixMultiplyF64TN",
    "matrixMultiplyF64NT",
    "matrixMultiplyF64NTOrdered",
    "matrixMultiplyF64NTOrderedWithWork",
    "matrixMultiplyC128TN",
    "matrixMultiplyC128NC",
    "eigen",
    "generalizedEigen",
    "factorization",
};

pub const factorization_declarations: []const []const u8 = &.{
    "Triangle",
    "Pivot",
    "Error",
    "luFactorize",
    "luSolve",
    "choleskyFactorize",
    "choleskySolve",
    "CholeskyInverse",
};

const grid_declarations: []const []const u8 = &.{
    "PeriodicLaplacianF64",
    "periodicLaplacianF64",
    "PeriodicPoissonF64",
    "PeriodicPoissonRequirementsF64",
    "PeriodicPoissonReportF64",
    "periodicPoissonRequirementsF64",
    "periodicPoissonF64",
    "periodicPoissonWithInitialF64",
};

const spectral_declarations: []const []const u8 = &.{
    "chebyshev",
};

pub const fft_declarations: []const []const u8 = &.{
    "Direction",
    "Error",
    "WorkspaceScalar",
    "ComplexPlan",
    "RealPlan",
    "TensorPlan",
    "VolumePlan",
    "NativePlan",
    "NativeTensorPlan",
};

pub const poisson_declarations: []const []const u8 = &.{
    "PeriodicPoissonF64",
    "PeriodicPoissonRequirementsF64",
    "PeriodicPoissonReportF64",
    "periodicPoissonRequirementsF64",
    "periodicPoissonF64",
    "periodicPoissonWithInitialF64",
    "FourierPlanF64",
};

pub const eigensolver_declarations: []const []const u8 = &.{
    "WorkspaceRequirement",
    "symmetricF64Workspace",
    "hermitianC128Workspace",
    "hermitianC128NativeWorkspace",
    "HermitianC128Native",
    "hermitianC128Native",
    "SymmetricF64",
    "SymmetricF64Ql",
    "HermitianC128",
    "HermitianC128Ql",
    "symmetricF64",
    "symmetricF64Ql",
    "hermitianC128",
    "hermitianC128Ql",
    "hermitianC128QlCertified",
};

pub const patterns_declarations: []const []const u8 = &.{
    "chebyshev",
    "LayoutError",
    "Operator",
};

pub const real_panels_declarations: []const []const u8 = &.{
    "IndexedRow",
    "Entry",
    "Compressed",
    "Stencil",
    "Step",
    "SeriesTerm",
    "Arithmetic",
    "Panel",
    "Action",
    "Error",
    "apply",
    "PreparedRows",
    "prepareRows",
    "prepareGather",
    "gatherPrepared",
    "gatherScaledPrepared",
    "accumulatePrepared",
    "stencilAccumulatePrepared",
    "stencilAccumulateSeriesPrepared",
    "stencilAccumulateProductsPrepared",
    "stencilAccumulateLineProductsPrepared",
    "releaseRows",
};

pub const explicit_declarations: []const []const u8 = &.{
    "SerialResources",
    "ConcurrentResources",
    "Context",
    "CallReport",
    "ConstColumnMajorMatrix",
    "ColumnMajorMatrix",
    "MatrixProductF64",
    "MatrixProductC128",
    "matrixMultiplyF64NN",
    "matrixMultiplyF64TN",
    "matrixMultiplyF64NT",
    "matrixMultiplyF64NTOrdered",
    "matrixMultiplyF64NTOrderedWithWork",
    "matrixMultiplyC128TN",
    "matrixMultiplyC128NC",
    "PreparedCsrVector",
    "real_panels",
    "PeriodicLaplacianF64",
    "periodicLaplacianF64",
    "PeriodicSolveF64",
    "PeriodicSolveRequirementsF64",
    "PeriodicSolveReportF64",
    "periodicSolveRequirementsF64",
    "periodicSolveF64",
    "periodicSolveWithInitialF64",
    "eigen",
    "factorization",
    "spectral",
};

pub const lapack_declarations: []const []const u8 = &.{
    "ComplexF32",
    "ComplexF64",
    "complexF32",
    "complexF64",
    "Matrix",
    "ConstMatrix",
    "matrix",
    "constMatrix",
    "PivotInt",
    "Error",
    "Triangle",
    "QOperation",
    "QSide",
    "choleskyFactorize",
    "choleskySolve",
    "luFactorize",
    "luSolve",
    "qrFactorize",
    "qrApplyQ",
    "qrApplyQSide",
    "qrGenerateQ",
    "qrLeastSquaresSolve",
    "SymmetricEigenOptions",
    "SymmetricEigenStatus",
    "SymmetricEigenResult",
    "symmetricEigenDecompose",
    "SvdOptions",
    "SvdStatus",
    "SvdResult",
    "SvdWorkspaceScalar",
    "svdWorkspaceLength",
    "svdDecompose",
    "svdRectangularWorkspaceLength",
    "svdRectangularScratchLength",
    "svdDecomposeRectangular",
};

pub const sparse_declarations: []const []const u8 = &.{
    "ComplexF32",
    "ComplexF64",
    "complexF32",
    "complexF64",
    "Error",
    "MatrixTransform",
    "ConstCsrMatrix",
    "constCsrMatrix",
    "ConstCsrMatrixWithIndexTypes",
    "constCsrMatrixWithIndexTypes",
    "ConstCscMatrix",
    "constCscMatrix",
    "ConstCooMatrix",
    "constCooMatrix",
    "ConversionRequirements",
    "cscToCsrRequirements",
    "cooToCsrRequirements",
    "cscToCsr",
    "cooToCsr",
    "ConstMatrix",
    "Matrix",
    "constMatrix",
    "matrix",
    "matrixVectorMultiply",
    "matrixMultiply",
    "Triangle",
    "Diagonal",
    "TriangularSolveFailure",
    "TriangularSolveResult",
    "triangularSolveWorkspaceLength",
    "triangularSolveInPlace",
    "InitialGuess",
    "ConjugateGradientStatus",
    "ConjugateGradientAccumulator",
    "ConjugateGradientResult",
    "conjugateGradientWorkspaceLength",
    "conjugateGradient",
    "PreparedCsrVector",
};

pub const zynum_blas_root_declarations: []const []const u8 = &.{
    "types",
    "runtime",
    "api",
    "BlasInt",
    "ComplexF32",
    "ComplexF64",
    "BlasError",
    "Error",
    "MatrixTransform",
    "MatrixOperation",
    "ConstVector",
    "Vector",
    "ConstMatrix",
    "Matrix",
    "constVector",
    "vector",
    "constMatrix",
    "matrix",
    "swapVectors",
    "copyVector",
    "scaleVector",
    "scaleVectorInto",
    "addScaledVector",
    "addScaledVectorInto",
    "combineVectors",
    "combineVectorsInto",
    "dotProduct",
    "conjugatedDotProduct",
    "euclideanNorm",
    "matrixVectorMultiplyWorkspaceLength",
    "matrixVectorMultiply",
    "matrixVectorMultiplyWithWorkspace",
    "matrixMultiplyWorkspaceLength",
    "matrixMultiply",
    "matrixMultiplyWithWorkspace",
};

pub const zynum_dot_blas_root_declarations: []const []const u8 = &.{
    "types",
    "runtime",
    "api",
    "BlasInt",
    "ComplexF32",
    "ComplexF64",
    "BlasError",
    "Error",
    "MatrixTransform",
    "MatrixOperation",
    "ConstVector",
    "Vector",
    "ConstMatrix",
    "Matrix",
    "constVector",
    "vector",
    "constMatrix",
    "matrix",
    "swapVectors",
    "copyVector",
    "scaleVector",
    "scaleVectorInto",
    "addScaledVector",
    "addScaledVectorInto",
    "combineVectors",
    "combineVectorsInto",
    "dotProduct",
    "conjugatedDotProduct",
    "euclideanNorm",
    "matrixVectorMultiplyWorkspaceLength",
    "matrixVectorMultiply",
    "matrixVectorMultiplyWithWorkspace",
    "matrixMultiplyWorkspaceLength",
    "matrixMultiply",
    "matrixMultiplyWithWorkspace",
};

pub const types_declarations: []const []const u8 = &.{
    "BlasInt",
    "ComplexF32",
    "ComplexF64",
    "Layout",
    "Transpose",
    "Uplo",
    "Diag",
    "Side",
    "complexF32",
    "complexF64",
};

pub const runtime_declarations: []const []const u8 = &.{
    "maximum_threads_env_name",
    "worker_stack_size",
    "setMaxThreads",
    "maxThreadsOverride",
    "totalThreadCount",
    "maxThreads",
    "helperThreadCount",
    "hasExplicitThreadLimit",
    "performanceThreadCount",
    "efficiencyThreadCount",
    "performanceL2Bytes",
    "cacheLineBytes",
    "selectedKernelTier",
    "configureWorkerThread",
};

pub const api_declarations: []const []const u8 = &.{
    "views",
    "aliasing",
    "operations",
    "BlasInt",
    "ComplexF32",
    "ComplexF64",
    "Error",
    "BlasError",
    "MatrixTransform",
    "MatrixOperation",
    "ConstVector",
    "Vector",
    "ConstMatrix",
    "Matrix",
    "constVector",
    "vector",
    "constMatrix",
    "matrix",
    "swapVectors",
    "copyVector",
    "scaleVector",
    "scaleVectorInto",
    "addScaledVector",
    "addScaledVectorInto",
    "combineVectors",
    "combineVectorsInto",
    "dotProduct",
    "conjugatedDotProduct",
    "euclideanNorm",
    "matrixVectorMultiplyWorkspaceLength",
    "matrixVectorMultiply",
    "matrixVectorMultiplyWithWorkspace",
    "matrixMultiplyWorkspaceLength",
    "matrixMultiply",
    "matrixMultiplyWithWorkspace",
};

pub const views_declarations: []const []const u8 = &.{
    "BlasInt",
    "ComplexF32",
    "ComplexF64",
    "Error",
    "BlasError",
    "runtime_checks_enabled",
    "MatrixTransform",
    "MatrixOperation",
    "expectScalarType",
    "toCoreTranspose",
    "requiredVectorStorageLength",
    "requiredMatrixStorageLength",
    "validateVectorStorage",
    "validateMatrixStorage",
    "optionField",
    "ConstVector",
    "Vector",
    "ConstMatrix",
    "Matrix",
    "constVector",
    "vector",
    "constMatrix",
    "matrix",
};

pub const aliasing_declarations: []const []const u8 = &.{
    "vectorsExactlyMatch",
    "vectorRange",
    "matrixRange",
    "vectorsOverlap",
    "vectorMatrixOverlap",
    "matricesOverlap",
    "ensureNoVectorOverlap",
    "ensureNoVectorMatrixOverlap",
    "ensureNoMatrixOverlap",
    "ensureNoPartialVectorOverlap",
};

pub const operations_declarations: []const []const u8 = &.{
    "Error",
    "BlasError",
    "matrixVectorMultiplyWorkspaceLength",
    "matrixMultiplyWorkspaceLength",
    "swapVectors",
    "copyVector",
    "scaleVector",
    "scaleVectorInto",
    "addScaledVector",
    "addScaledVectorInto",
    "combineVectors",
    "combineVectorsInto",
    "dotProduct",
    "conjugatedDotProduct",
    "euclideanNorm",
    "matrixVectorMultiply",
    "matrixVectorMultiplyWithWorkspace",
    "matrixMultiply",
    "matrixMultiplyWithWorkspace",
};

// The implementation exposes diagnostic hooks only while compiling tests.
const operation_namespace_declarations = if (@import("builtin").is_test)
    operations_declarations ++ &[_][]const u8{"testing"}
else
    operations_declarations;

pub const namespaces = [_]Namespace{
    namespace(.zynum_lapack, .zynum, .lapack, "zynum.lapack", "lapack", "src/lapack.zig", "zynum.lapack -> src/lapack.zig", .direct_namespace_import, lapack_declarations),
    namespace(.zynum_sparse, .zynum, .sparse, "zynum.sparse", "sparse", "src/sparse.zig", "zynum.sparse -> src/sparse.zig", .direct_namespace_import, sparse_declarations),
    namespace(.zynum, .zynum, .root, "zynum", "zynum", "src/facades/zynum.zig", "zynum -> zynum.blas", .compatibility_facade, zynum_root_declarations),
    namespace(.zynum_explicit, .zynum, .explicit, "zynum.explicit", "zynum.explicit", "src/zynum.zig", "zynum.explicit -> src/zynum.zig", .namespace_alias, explicit_declarations),
    namespace(.zynum_real_panels, .zynum, .real_panels, "zynum.explicit.real_panels", "zynum.explicit.real_panels", "src/numerics/real_panels.zig", "zynum.explicit.real_panels -> native_real_panels.api", .namespace_alias, real_panels_declarations),
    namespace(.zynum_execution, .zynum, .execution, "zynum.execution", "zynum.execution", "src/facades/explicit.zig", "zynum.execution -> src/facades/explicit.zig", .namespace_alias, execution_declarations),
    namespace(.zynum_dense, .zynum, .dense, "zynum.dense", "zynum.dense", "src/facades/explicit.zig", "zynum.dense -> src/facades/explicit.zig", .namespace_alias, dense_declarations),
    namespace(.zynum_factorization, .zynum, .factorization, "zynum.dense.factorization", "zynum.explicit.factorization", "src/lapack/explicit_factorization.zig", "zynum.dense.factorization -> zynum.explicit.factorization", .transitive_namespace_alias, factorization_declarations),
    namespace(.zynum_grid, .zynum, .grid, "zynum.grid", "zynum.grid", "src/facades/explicit.zig", "zynum.grid -> src/facades/explicit.zig", .namespace_alias, grid_declarations),
    namespace(.zynum_spectral, .zynum, .spectral, "zynum.spectral", "zynum.spectral", "src/facades/explicit.zig", "zynum.spectral -> src/facades/explicit.zig", .namespace_alias, spectral_declarations),
    namespace(.zynum_fft, .zynum, .fft, "zynum.fft", "zynum.fft", "src/fft/public.zig", "zynum.fft -> core.fft", .transitive_namespace_alias, fft_declarations),
    namespace(.zynum_poisson, .zynum, .poisson, "zynum.poisson", "zynum.poisson", "src/facades/explicit.zig", "zynum.poisson -> src/facades/explicit.zig", .namespace_alias, poisson_declarations),
    namespace(.zynum_eigensolver, .zynum, .eigensolver, "zynum.eigensolver", "zynum.explicit.eigen", "src/lapack/explicit_eigen.zig", "zynum.eigensolver -> zynum.dense.eigen -> zynum.explicit.eigen", .transitive_namespace_alias, eigensolver_declarations),
    namespace(.zynum_patterns, .zynum, .patterns, "zynum.patterns", "zynum.patterns", "src/patterns/root.zig", "zynum.patterns -> core.patterns", .transitive_namespace_alias, patterns_declarations),
    namespace(.zynum_types, .zynum, .types, "zynum.types", "blas.types", "src/blas/types.zig", "zynum.types -> zynum.blas.types", .namespace_alias, types_declarations),
    namespace(.zynum_runtime, .zynum, .runtime, "zynum.runtime", "blas.runtime", "src/blas/runtime.zig", "zynum.runtime -> zynum.blas.runtime", .namespace_alias, runtime_declarations),
    namespace(.zynum_api, .zynum, .api, "zynum.api", "blas.api", "src/blas/api.zig", "zynum.api -> zynum.blas.api", .namespace_alias, api_declarations),
    namespace(.zynum_api_views, .zynum, .api_views, "zynum.api.views", "blas.api.views", "src/blas/api/views.zig", "zynum.api.views -> zynum.blas.api.views", .transitive_namespace_alias, views_declarations),
    namespace(.zynum_api_aliasing, .zynum, .api_aliasing, "zynum.api.aliasing", "blas.api.aliasing", "src/blas/api/aliasing.zig", "zynum.api.aliasing -> zynum.blas.api.aliasing", .transitive_namespace_alias, aliasing_declarations),
    namespace(.zynum_api_operations, .zynum, .api_operations, "zynum.api.operations", "blas.api.operations", "src/blas/api/operations.zig", "zynum.api.operations -> zynum.blas.api.operations", .transitive_namespace_alias, operation_namespace_declarations),

    namespace(.zynum_blas, .zynum_blas, .root, "zynum-blas", "blas", "src/facades/blas.zig", "zynum-blas -> types + runtime + api", .module_facade, zynum_blas_root_declarations),
    namespace(.zynum_blas_types, .zynum_blas, .types, "zynum-blas.types", "blas.types", "src/blas/types.zig", "zynum-blas.types -> src/blas/types.zig", .direct_namespace_import, types_declarations),
    namespace(.zynum_blas_runtime, .zynum_blas, .runtime, "zynum-blas.runtime", "blas.runtime", "src/blas/runtime.zig", "zynum-blas.runtime -> src/blas/runtime.zig", .direct_namespace_import, runtime_declarations),
    namespace(.zynum_blas_api, .zynum_blas, .api, "zynum-blas.api", "blas.api", "src/blas/api.zig", "zynum-blas.api -> src/blas/api.zig", .api_facade, api_declarations),
    namespace(.zynum_blas_api_views, .zynum_blas, .api_views, "zynum-blas.api.views", "blas.api.views", "src/blas/api/views.zig", "zynum-blas.api.views -> src/blas/api/views.zig", .direct_namespace_import, views_declarations),
    namespace(.zynum_blas_api_aliasing, .zynum_blas, .api_aliasing, "zynum-blas.api.aliasing", "blas.api.aliasing", "src/blas/api/aliasing.zig", "zynum-blas.api.aliasing -> src/blas/api/aliasing.zig", .direct_namespace_import, aliasing_declarations),
    namespace(.zynum_blas_api_operations, .zynum_blas, .api_operations, "zynum-blas.api.operations", "blas.api.operations", "src/blas/api/operations.zig", "zynum-blas.api.operations -> src/blas/api/operations.zig", .direct_namespace_import, operation_namespace_declarations),

    namespace(.zynum_dot_blas, .zynum_dot_blas, .root, "zynum.blas", "blas", "src/blas.zig", "zynum.blas -> types + runtime + api", .module_facade, zynum_dot_blas_root_declarations),
    namespace(.zynum_dot_blas_types, .zynum_dot_blas, .types, "zynum.blas.types", "blas.types", "src/blas/types.zig", "zynum.blas.types -> src/blas/types.zig", .direct_namespace_import, types_declarations),
    namespace(.zynum_dot_blas_runtime, .zynum_dot_blas, .runtime, "zynum.blas.runtime", "blas.runtime", "src/blas/runtime.zig", "zynum.blas.runtime -> src/blas/runtime.zig", .direct_namespace_import, runtime_declarations),
    namespace(.zynum_dot_blas_api, .zynum_dot_blas, .api, "zynum.blas.api", "blas.api", "src/blas/api.zig", "zynum.blas.api -> src/blas/api.zig", .api_facade, api_declarations),
    namespace(.zynum_dot_blas_api_views, .zynum_dot_blas, .api_views, "zynum.blas.api.views", "blas.api.views", "src/blas/api/views.zig", "zynum.blas.api.views -> src/blas/api/views.zig", .direct_namespace_import, views_declarations),
    namespace(.zynum_dot_blas_api_aliasing, .zynum_dot_blas, .api_aliasing, "zynum.blas.api.aliasing", "blas.api.aliasing", "src/blas/api/aliasing.zig", "zynum.blas.api.aliasing -> src/blas/api/aliasing.zig", .direct_namespace_import, aliasing_declarations),
    namespace(.zynum_dot_blas_api_operations, .zynum_dot_blas, .api_operations, "zynum.blas.api.operations", "blas.api.operations", "src/blas/api/operations.zig", "zynum.blas.api.operations -> src/blas/api/operations.zig", .direct_namespace_import, operation_namespace_declarations),
};

pub const signature_closure = [_]SignatureClosure{
    closure(.zynum, "zynum.api.views.toCoreTranspose", .return_type, "fn (MatrixTransform) TransposeMode", "blas.core.shared.scalar.TransposeMode", "src/blas/core/shared/scalar.zig", "zynum.api.views -> zynum.blas.api.views -> blas.core.TransposeMode", .internal_public),
    closure(.zynum_blas, "zynum-blas.api.views.toCoreTranspose", .return_type, "fn (MatrixTransform) TransposeMode", "blas.core.shared.scalar.TransposeMode", "src/blas/core/shared/scalar.zig", "zynum-blas.api.views -> blas.core.TransposeMode", .internal_public),
    closure(.zynum_dot_blas, "zynum.blas.api.views.toCoreTranspose", .return_type, "fn (MatrixTransform) TransposeMode", "blas.core.shared.scalar.TransposeMode", "src/blas/core/shared/scalar.zig", "zynum.blas.api.views -> blas.core.TransposeMode", .internal_public),

    closure(.zynum, "zynum.api.aliasing.vectorRange", .error_union_payload, "fn (type, anytype) Error!ByteRange", "blas.api.aliasing.ByteRange", "src/blas/api/aliasing.zig", "zynum.api.aliasing -> zynum.blas.api.aliasing.ByteRange", .lexical_private),
    closure(.zynum, "zynum.api.aliasing.matrixRange", .error_union_payload, "fn (type, anytype) Error!ByteRange", "blas.api.aliasing.ByteRange", "src/blas/api/aliasing.zig", "zynum.api.aliasing -> zynum.blas.api.aliasing.ByteRange", .lexical_private),
    closure(.zynum_blas, "zynum-blas.api.aliasing.vectorRange", .error_union_payload, "fn (type, anytype) Error!ByteRange", "blas.api.aliasing.ByteRange", "src/blas/api/aliasing.zig", "zynum-blas.api.aliasing -> blas.api.aliasing.ByteRange", .lexical_private),
    closure(.zynum_blas, "zynum-blas.api.aliasing.matrixRange", .error_union_payload, "fn (type, anytype) Error!ByteRange", "blas.api.aliasing.ByteRange", "src/blas/api/aliasing.zig", "zynum-blas.api.aliasing -> blas.api.aliasing.ByteRange", .lexical_private),
    closure(.zynum_dot_blas, "zynum.blas.api.aliasing.vectorRange", .error_union_payload, "fn (type, anytype) Error!ByteRange", "blas.api.aliasing.ByteRange", "src/blas/api/aliasing.zig", "zynum.blas.api.aliasing -> blas.api.aliasing.ByteRange", .lexical_private),
    closure(.zynum_dot_blas, "zynum.blas.api.aliasing.matrixRange", .error_union_payload, "fn (type, anytype) Error!ByteRange", "blas.api.aliasing.ByteRange", "src/blas/api/aliasing.zig", "zynum.blas.api.aliasing -> blas.api.aliasing.ByteRange", .lexical_private),

    closure(.zynum, "zynum.runtime.configureWorkerThread", .parameter_type, "fn (?usize) void", "blas.runtime", "src/blas/runtime.zig", "zynum.runtime -> zynum.blas.runtime.configureWorkerThread", .public),
    closure(.zynum_blas, "zynum-blas.runtime.configureWorkerThread", .parameter_type, "fn (?usize) void", "blas.runtime", "src/blas/runtime.zig", "zynum-blas.runtime.configureWorkerThread", .public),
    closure(.zynum_dot_blas, "zynum.blas.runtime.configureWorkerThread", .parameter_type, "fn (?usize) void", "blas.runtime", "src/blas/runtime.zig", "zynum.blas.runtime.configureWorkerThread", .public),

    closure(.zynum, "zynum.runtime.shutdown", .public_absence, "absent", "none", "src/blas/runtime.zig", "no public Zig forwarding path", .absent),
    closure(.zynum_blas, "zynum-blas.runtime.shutdown", .public_absence, "absent", "none", "src/blas/runtime.zig", "no public Zig forwarding path", .absent),
    closure(.zynum_dot_blas, "zynum.blas.runtime.shutdown", .public_absence, "absent", "none", "src/blas/runtime.zig", "no public Zig forwarding path", .absent),
};

/// One explicit row per declaration owned by the public leaf namespaces.
pub const owner_declarations = [_]OwnerDeclaration{
    owner("zynum.explicit", "SerialResources", "src/zynum.zig", .type_alias, "const SerialResources = execution.SerialResources", "caller-owned serial resource provider with a caller-supplied allocator and shared live scratch limit"),
    owner("zynum.explicit", "ConcurrentResources", "src/zynum.zig", .type_alias, "const ConcurrentResources = execution.ConcurrentResources", "caller-owned parallel resource provider with a borrowed scheduler and bounded scratch"),
    owner("zynum.explicit", "Context", "src/zynum.zig", .type_alias, "const Context = execution.Context", "borrowed execution context whose operations and resource pins must retire before close"),
    owner("zynum.explicit", "CallReport", "src/zynum.zig", .type_alias, "const CallReport = execution.CallReport", "provider diagnostics and output state for one synchronous call"),
    owner("zynum.explicit", "ConstColumnMajorMatrix", "src/zynum.zig", .generic_function, "fn (comptime T: type) type", "borrowed column-major input with native-width dimensions and explicit leading dimension"),
    owner("zynum.explicit", "ColumnMajorMatrix", "src/zynum.zig", .generic_function, "fn (comptime T: type) type", "borrowed column-major output with native-width dimensions and explicit leading dimension"),
    owner("zynum.explicit", "MatrixProductF64", "src/zynum.zig", .type_alias, "const MatrixProductF64 = native.MatrixProductF64", "checked real f64 matrix views with product_scale = one and result_scale = zero"),
    owner("zynum.explicit", "MatrixProductC128", "src/zynum.zig", .type_alias, "const MatrixProductC128 = native.MatrixProductC128", "checked complex f64 matrix views with product_scale = one and result_scale = zero"),
    owner("zynum.explicit", "matrixMultiplyF64NN", "src/zynum.zig", .function, "fn (*Context, MatrixProductF64, *CallReport) NativeError!void", "synchronous checked column-major real f64 product with normal left and right operands"),
    owner("zynum.explicit", "matrixMultiplyF64TN", "src/zynum.zig", .function, "fn (*Context, MatrixProductF64, *CallReport) NativeError!void", "synchronous checked column-major real f64 product with a transposed left operand and a normal right operand"),
    owner("zynum.explicit", "matrixMultiplyF64NT", "src/zynum.zig", .function, "fn (*Context, MatrixProductF64, *CallReport) NativeError!void", "synchronous checked column-major real f64 product with a normal left operand and a transposed right operand"),
    owner("zynum.explicit", "matrixMultiplyF64NTOrdered", "src/zynum.zig", .function, "fn (*Context, MatrixProductF64, *CallReport) NativeError!void", "synchronous checked column-major real f64 product with a transposed right operand and increasing-k fused accumulation"),
    owner("zynum.explicit", "matrixMultiplyF64NTOrderedWithWork", "src/zynum.zig", .function, "fn (*Context, MatrixProductF64, []f64, *CallReport) NativeError!void", "ordered NT with an optional disjoint caller-owned workspace and checked synchronous provider"),
    owner("zynum.explicit", "matrixMultiplyC128TN", "src/zynum.zig", .function, "fn (*Context, MatrixProductC128, *CallReport) NativeError!void", "synchronous checked column-major complex f64 product with an ordinary transposed left operand and a normal right operand"),
    owner("zynum.explicit", "matrixMultiplyC128NC", "src/zynum.zig", .function, "fn (*Context, MatrixProductC128, *CallReport) NativeError!void", "synchronous checked column-major complex f64 product with a normal left operand and an adjoint right operand"),
    owner("zynum.explicit", "PreparedCsrVector", "src/zynum.zig", .function, "fn (comptime T: type, comptime I: type) type", "explicitly allocated immutable real CSR matrix-vector plan"),
    owner("zynum.explicit", "real_panels", "src/zynum.zig", .namespace, "const real_panels = native_real_panels.api", "ordered operators on borrowed f64 rows"),
    owner("zynum.explicit", "PeriodicLaplacianF64", "src/zynum.zig", .type_alias, "const PeriodicLaplacianF64 = native_grid.PeriodicLaplacianF64", "three-dimensional periodic grid shape, input and output buffers, and inverse squared spacings"),
    owner("zynum.explicit", "periodicLaplacianF64", "src/zynum.zig", .function, "fn (*Context, PeriodicLaplacianF64, *CallReport) Error!void", "synchronous checked periodic-grid f64 operator on disjoint input and output storage"),
    owner("zynum.explicit", "PeriodicSolveF64", "src/zynum.zig", .type_alias, "const PeriodicSolveF64 = native_grid_solve.Problem", "periodic grid and convergence options for a zero-mean solution"),
    owner("zynum.explicit", "PeriodicSolveRequirementsF64", "src/zynum.zig", .type_alias, "const PeriodicSolveRequirementsF64 = native_grid_solve.Requirements", "grid and workspace extents for a single solve"),
    owner("zynum.explicit", "PeriodicSolveReportF64", "src/zynum.zig", .type_alias, "const PeriodicSolveReportF64 = native_grid_solve.Report", "iteration outcome and verified residual"),
    owner("zynum.explicit", "periodicSolveRequirementsF64", "src/zynum.zig", .function, "fn (PeriodicSolveF64) SizingError!PeriodicSolveRequirementsF64", "workspace sizing without admission or allocation"),
    owner("zynum.explicit", "periodicSolveF64", "src/zynum.zig", .function, "fn (*Context, PeriodicSolveF64, []const f64, []f64, []f64, *PeriodicSolveReportF64) Error!void", "synchronous solve with verified publication and caller-owned workspace"),
    owner("zynum.explicit", "periodicSolveWithInitialF64", "src/zynum.zig", .function, "fn (*Context, PeriodicSolveF64, []const f64, []const f64, []f64, []f64, *PeriodicSolveReportF64) Error!void", "synchronous solve with a projected initial grid, verified publication and caller-owned workspace"),
    owner("zynum.explicit", "eigen", "src/zynum.zig", .namespace, "const eigen = @import(\"lapack/explicit_eigen.zig\")", "standard Hermitian and generalized-definite eigensolvers"),
    owner("zynum.explicit", "factorization", "src/zynum.zig", .namespace, "const factorization = @import(\"lapack/explicit_factorization.zig\")", "checked LU and Cholesky operations"),
    owner("zynum.explicit", "spectral", "src/zynum.zig", .namespace, "const spectral = @import(\"patterns/spectral/explicit.zig\")", "checked Chebyshev series and raw moments"),

    owner("zynum.explicit.factorization", "Triangle", "src/lapack/explicit_factorization.zig", .type_alias, "const Triangle = validation.Triangle", "triangle containing the Cholesky factor"),
    owner("zynum.explicit.factorization", "Pivot", "src/lapack/explicit_factorization.zig", .type_alias, "const Pivot = views.BlasInt", "zero-based LU swap destination"),
    owner("zynum.explicit.factorization", "Error", "src/lapack/explicit_factorization.zig", .error_set, "const Error = validation.Error || error{ ExtentOverflow, ContextClosing, CounterOverflow }", "validation and operation admission errors"),
    owner("zynum.explicit.factorization", "luFactorize", "src/lapack/explicit_factorization.zig", .generic_function, "fn (*Context, comptime T: type, Matrix(T), []Pivot, *CallReport) Error!usize", "in-place partial-pivot LU"),
    owner("zynum.explicit.factorization", "luSolve", "src/lapack/explicit_factorization.zig", .generic_function, "fn (*Context, comptime T: type, ConstMatrix(T), []const Pivot, Matrix(T), *CallReport) Error!usize", "overwrite right-hand sides from square LU factors"),
    owner("zynum.explicit.factorization", "choleskyFactorize", "src/lapack/explicit_factorization.zig", .generic_function, "fn (*Context, comptime T: type, Matrix(T), Triangle, *CallReport) Error!usize", "in-place selected-triangle Cholesky"),
    owner("zynum.explicit.factorization", "choleskySolve", "src/lapack/explicit_factorization.zig", .generic_function, "fn (*Context, comptime T: type, ConstMatrix(T), Matrix(T), Triangle, *CallReport) Error!usize", "overwrite right-hand sides from a Cholesky factor"),
    owner("zynum.explicit.factorization", "CholeskyInverse", "src/lapack/explicit_factorization.zig", .generic_function, "fn (comptime T: type) type", "borrow a real Cholesky factor as a reusable inverse action"),

    owner("zynum.fft", "Direction", "src/fft/public.zig", .type_alias, "const Direction = core.Direction", "forward uses the negative exponential and backward the positive exponential"),
    owner("zynum.fft", "Error", "src/fft/public.zig", .error_set, "const Error = @import(\"native.zig\").Error", "checked geometry, storage and finite-value errors including unsupported native transform lengths"),
    owner("zynum.fft", "WorkspaceScalar", "src/fft/public.zig", .generic_function, "fn (comptime C: type) type", "widened scalar of caller-owned workspace for complex type C"),
    owner("zynum.fft", "ComplexPlan", "src/fft/public.zig", .type_alias, "const ComplexPlan = core.ComplexPlan", "one-dimensional unnormalized complex transform with caller-owned workspace"),
    owner("zynum.fft", "RealPlan", "src/fft/public.zig", .type_alias, "const RealPlan = core.RealPlan", "one-dimensional unnormalized real transform with caller-owned workspace"),
    owner("zynum.fft", "TensorPlan", "src/fft/public.zig", .type_alias, "const TensorPlan = core.TensorPlan", "unnormalized transforms of contiguous row-major tensors"),
    owner("zynum.fft", "VolumePlan", "src/fft/public.zig", .type_alias, "const VolumePlan = core.VolumePlan", "unnormalized transforms of contiguous three-dimensional grids"),
    owner("zynum.fft", "NativePlan", "src/fft/public.zig", .generic_function, "fn (comptime C: type) type", "preplanned complex transform in the selected working precision with caller-owned storage"),
    owner("zynum.fft", "NativeTensorPlan", "src/fft/public.zig", .generic_function, "fn (comptime C: type) type", "preplanned complex and real transforms of row-major tensors with caller-owned storage"),

    owner("zynum.poisson", "PeriodicPoissonF64", "src/facades/explicit.zig", .type_alias, "const PeriodicPoissonF64 = grid.PeriodicPoissonF64", "same iterative Poisson contract as zynum.grid"),
    owner("zynum.poisson", "PeriodicPoissonRequirementsF64", "src/facades/explicit.zig", .type_alias, "const PeriodicPoissonRequirementsF64 = grid.PeriodicPoissonRequirementsF64", "same iterative Poisson contract as zynum.grid"),
    owner("zynum.poisson", "PeriodicPoissonReportF64", "src/facades/explicit.zig", .type_alias, "const PeriodicPoissonReportF64 = grid.PeriodicPoissonReportF64", "same iterative Poisson contract as zynum.grid"),
    owner("zynum.poisson", "periodicPoissonRequirementsF64", "src/facades/explicit.zig", .function, "const periodicPoissonRequirementsF64 = grid.periodicPoissonRequirementsF64", "same iterative Poisson contract as zynum.grid"),
    owner("zynum.poisson", "periodicPoissonF64", "src/facades/explicit.zig", .function, "const periodicPoissonF64 = grid.periodicPoissonF64", "same iterative Poisson contract as zynum.grid"),
    owner("zynum.poisson", "periodicPoissonWithInitialF64", "src/facades/explicit.zig", .function, "const periodicPoissonWithInitialF64 = grid.periodicPoissonWithInitialF64", "same iterative Poisson contract as zynum.grid"),
    owner("zynum.poisson", "FourierPlanF64", "src/facades/explicit.zig", .type_alias, "const FourierPlanF64 = core.periodic_fourier.Plan", "preplanned periodic finite-difference Poisson solve using caller-owned f64 storage"),

    owner("zynum.explicit.real_panels", "IndexedRow", "src/numerics/real_panels.zig", .type_alias, "const IndexedRow = kernel.IndexedRow", "one ordered gather row"),
    owner("zynum.explicit.real_panels", "Entry", "src/numerics/real_panels.zig", .type_alias, "const Entry = kernel.Entry", "one weighted source row"),
    owner("zynum.explicit.real_panels", "Compressed", "src/numerics/real_panels.zig", .type_alias, "const Compressed = kernel.Compressed", "compressed destination rows"),
    owner("zynum.explicit.real_panels", "Stencil", "src/numerics/real_panels.zig", .type_alias, "const Stencil = kernel.Stencil", "periodic geometry and coefficients"),
    owner("zynum.explicit.real_panels", "Step", "src/numerics/real_panels.zig", .type_alias, "const Step = kernel.Step", "mapped recurrence and optional series destination"),
    owner("zynum.explicit.real_panels", "SeriesTerm", "src/numerics/real_panels.zig", .type_alias, "const SeriesTerm = kernel.SeriesTerm", "destination and complex coefficient for one series"),
    owner("zynum.explicit.real_panels", "Arithmetic", "src/numerics/real_panels.zig", .type_alias, "const Arithmetic = kernel.Arithmetic", "contraction policy"),
    owner("zynum.explicit.real_panels", "Panel", "src/numerics/real_panels.zig", .type_alias, "const Panel = kernel.Panel", "packed row storage and bounds"),
    owner("zynum.explicit.real_panels", "Action", "src/numerics/real_panels.zig", .type_alias, "const Action = kernel.Action", "gather, accumulation or periodic stencil"),
    owner("zynum.explicit.real_panels", "Error", "src/numerics/real_panels.zig", .error_set, "const Error = CallError", "validation and provider errors"),
    owner("zynum.explicit.real_panels", "apply", "src/numerics/real_panels.zig", .function, "fn (*Context, Panel, Action, *CallReport) Error!void", "synchronous checked row operation"),
    owner("zynum.explicit.real_panels", "PreparedRows", "src/numerics/real_panels.zig", .type_alias, "const PreparedRows = plans.Handle", "opaque context-bound compressed row plan"),
    owner("zynum.explicit.real_panels", "prepareRows", "src/numerics/real_panels.zig", .function, "fn (*Context, usize, Compressed, *CallReport) Error!*PreparedRows", "validate and retain a private row copy"),
    owner("zynum.explicit.real_panels", "prepareGather", "src/numerics/real_panels.zig", .function, "fn (*Context, usize, []const IndexedRow, *CallReport) Error!*PreparedRows", "validate and retain a private gather snapshot"),
    owner("zynum.explicit.real_panels", "gatherPrepared", "src/numerics/real_panels.zig", .function, "fn (*Context, Panel, *const PreparedRows, *CallReport) Error!void", "compute ordered sums from positive zero"),
    owner("zynum.explicit.real_panels", "gatherScaledPrepared", "src/numerics/real_panels.zig", .function, "fn (*Context, Panel, *const PreparedRows, []const f64, *CallReport) Error!void", "apply one scale per gathered row in the same batch"),
    owner("zynum.explicit.real_panels", "accumulatePrepared", "src/numerics/real_panels.zig", .function, "fn (*Context, Panel, *const PreparedRows, *CallReport) Error!void", "accumulate the prepared rows in stored order"),
    owner("zynum.explicit.real_panels", "stencilAccumulatePrepared", "src/numerics/real_panels.zig", .function, "fn (*Context, Panel, Stencil, *const PreparedRows, []const f64, ?Step, *CallReport) Error!void", "apply a periodic stencil and prepared scatter with an optional recurrence"),
    owner("zynum.explicit.real_panels", "stencilAccumulateSeriesPrepared", "src/numerics/real_panels.zig", .function, "fn (*Context, Panel, Stencil, *const PreparedRows, []const f64, []const f64, []const SeriesTerm, *CallReport) Error!void", "advance the recurrence and accumulate several interleaved complex series"),
    owner("zynum.explicit.real_panels", "stencilAccumulateProductsPrepared", "src/numerics/real_panels.zig", .function, "fn (*Context, Panel, Stencil, *const PreparedRows, []const f64, []const f64, []const f64, f64, []f64, *CallReport) Error!void", "advance the recurrence and overwrite one or three lane reductions"),
    owner("zynum.explicit.real_panels", "stencilAccumulateLineProductsPrepared", "src/numerics/real_panels.zig", .function, "fn (*Context, Panel, Stencil, *const PreparedRows, []const f64, []const f64, []const f64, f64, []f64, *CallReport) Error!void", "advance the recurrence and reduce lane products in a fixed x-line order"),
    owner("zynum.explicit.real_panels", "releaseRows", "src/numerics/real_panels.zig", .function, "fn (*Context, *PreparedRows, *CallReport) Error!void", "release the retained row plan"),
    owner("zynum.explicit.eigen", "WorkspaceRequirement", "src/lapack/explicit_eigen.zig", .nominal_type, "struct { bytes: usize, alignment: usize }", "workspace size and alignment"),
    owner("zynum.explicit.eigen", "symmetricF64Workspace", "src/lapack/explicit_eigen.zig", .function, "fn (order: usize) error{ExtentOverflow}!WorkspaceRequirement", "workspace for a real symmetric definite pencil"),
    owner("zynum.explicit.eigen", "hermitianC128Workspace", "src/lapack/explicit_eigen.zig", .function, "fn (order: usize) error{ExtentOverflow, InvalidLength}!WorkspaceRequirement", "workspace for a complex Hermitian definite pencil"),
    owner("zynum.explicit.eigen", "SymmetricF64", "src/lapack/explicit_eigen.zig", .nominal_type, "struct", "borrowed inputs and outputs for the symmetric Jacobi algorithm"),
    owner("zynum.explicit.eigen", "SymmetricF64Ql", "src/lapack/explicit_eigen.zig", .nominal_type, "struct", "borrowed inputs and outputs for the symmetric tridiagonal QL algorithm"),
    owner("zynum.explicit.eigen", "HermitianC128", "src/lapack/explicit_eigen.zig", .nominal_type, "struct", "borrowed inputs and outputs for the Hermitian Jacobi algorithm"),
    owner("zynum.explicit.eigen", "HermitianC128Ql", "src/lapack/explicit_eigen.zig", .nominal_type, "struct", "borrowed inputs and outputs for the Hermitian tridiagonal QL algorithm"),
    owner("zynum.explicit.eigen", "symmetricF64", "src/lapack/explicit_eigen.zig", .function, "fn (*Context, SymmetricF64, *CallReport) symmetric.Error!symmetric.Result", "checked generalized real symmetric Jacobi eigensolve"),
    owner("zynum.explicit.eigen", "symmetricF64Ql", "src/lapack/explicit_eigen.zig", .function, "fn (*Context, SymmetricF64Ql, *CallReport) symmetric.Error!symmetric.QlResult", "checked generalized real symmetric tridiagonal QL eigensolve"),
    owner("zynum.explicit.eigen", "hermitianC128", "src/lapack/explicit_eigen.zig", .function, "fn (*Context, HermitianC128, *CallReport) hermitian.Error!hermitian.Result", "checked generalized complex Hermitian Jacobi eigensolve"),
    owner("zynum.explicit.eigen", "hermitianC128Ql", "src/lapack/explicit_eigen.zig", .function, "fn (*Context, HermitianC128Ql, *CallReport) hermitian.Error!hermitian.QlResult", "checked generalized complex Hermitian tridiagonal QL eigensolve"),
    owner("zynum.explicit.eigen", "hermitianC128QlCertified", "src/lapack/explicit_eigen.zig", .function, "fn (*Context, HermitianC128Ql, *CallReport) hermitian.Error!hermitian.CertifiedQlResult", "opt-in native normwise certificate with disjoint signed spectral enclosures and widened QL fallback"),

    owner("zynum.explicit.eigen", "hermitianC128NativeWorkspace", "src/lapack/explicit_eigen.zig", .function, "fn (order: usize, vectors: bool) error{ExtentOverflow}!WorkspaceRequirement", "standard Hermitian workspace with optional eigenvectors"),
    owner("zynum.explicit.eigen", "HermitianC128Native", "src/lapack/explicit_eigen.zig", .nominal_type, "struct", "borrowed standard Hermitian matrix and outputs"),
    owner("zynum.explicit.eigen", "hermitianC128Native", "src/lapack/explicit_eigen.zig", .function, "fn (*Context, HermitianC128Native, *CallReport) HermitianC128Native.Error!HermitianC128Native.Result", "standard Hermitian eigenvalues and optional eigenvectors"),

    owner("zynum.patterns", "chebyshev", "src/patterns/root.zig", .namespace, "const chebyshev = @import(\"spectral/explicit.zig\")", "same interval-scaled F64 Chebyshev series and moments contract as zynum.spectral.chebyshev"),
    owner("zynum.patterns", "LayoutError", "src/patterns/root.zig", .error_set, "const LayoutError = storage.Error || error{...}", "checked action shape, storage and plan-tree limits"),
    owner("zynum.patterns", "Operator", "src/patterns/root.zig", .generic_function, "fn (comptime T: type) type", "composable borrowed square actions over f32, f64, ComplexF32 or ComplexF64"),

    owner("blas.types", "BlasInt", "src/blas/types.zig", .type_alias, "const BlasInt = i32", "signed 32-bit BLAS integer"),
    owner("blas.types", "ComplexF32", "src/blas/types.zig", .nominal_type, "extern struct { re: f32, im: f32 }", "two-component complex f32 ABI value"),
    owner("blas.types", "ComplexF64", "src/blas/types.zig", .nominal_type, "extern struct { re: f64, im: f64 }", "two-component complex f64 ABI value"),
    owner("blas.types", "Layout", "src/blas/types.zig", .nominal_type, "enum(c_int) { row_major = 101, col_major = 102 }", "matrix storage layout code"),
    owner("blas.types", "Transpose", "src/blas/types.zig", .nominal_type, "enum(c_int) { no_trans = 111, trans = 112, conj_trans = 113 }", "matrix transpose code"),
    owner("blas.types", "Uplo", "src/blas/types.zig", .nominal_type, "enum(c_int) { upper = 121, lower = 122 }", "stored triangle code"),
    owner("blas.types", "Diag", "src/blas/types.zig", .nominal_type, "enum(c_int) { non_unit = 131, unit = 132 }", "diagonal interpretation code"),
    owner("blas.types", "Side", "src/blas/types.zig", .nominal_type, "enum(c_int) { left = 141, right = 142 }", "matrix operand side code"),
    owner("blas.types", "complexF32", "src/blas/types.zig", .function, "fn (re: f32, im: f32) ComplexF32", "construct ComplexF32 with result.re = re and result.im = im"),
    owner("blas.types", "complexF64", "src/blas/types.zig", .function, "fn (re: f64, im: f64) ComplexF64", "construct ComplexF64 with result.re = re and result.im = im"),

    owner("blas.runtime", "maximum_threads_env_name", "src/blas/runtime.zig", .constant, "const maximum_threads_env_name = \"ZYNUM_MAXIMUM_THREADS\"", "supported process thread-limit name"),
    owner("blas.runtime", "worker_stack_size", "src/blas/runtime.zig", .constant, "usize = 2 * 1024 * 1024", "worker stack byte count"),
    owner("blas.runtime", "setMaxThreads", "src/blas/runtime.zig", .function, "fn (n: usize) void", "set the process-local thread override"),
    owner("blas.runtime", "maxThreadsOverride", "src/blas/runtime.zig", .function, "fn () usize", "read the process-local thread override"),
    owner("blas.runtime", "totalThreadCount", "src/blas/runtime.zig", .function, "fn () usize", "return detected total logical threads"),
    owner("blas.runtime", "maxThreads", "src/blas/runtime.zig", .function, "fn () usize", "return the effective capped thread count"),
    owner("blas.runtime", "helperThreadCount", "src/blas/runtime.zig", .function, "fn (max_helpers: usize) usize", "cap helper threads below the effective total"),
    owner("blas.runtime", "hasExplicitThreadLimit", "src/blas/runtime.zig", .function, "fn () bool", "report whether an override or supported process limit is active"),
    owner("blas.runtime", "performanceThreadCount", "src/blas/runtime.zig", .function, "fn () usize", "return detected performance-thread capacity or zero"),
    owner("blas.runtime", "efficiencyThreadCount", "src/blas/runtime.zig", .function, "fn () usize", "return detected efficiency-thread capacity or zero"),
    owner("blas.runtime", "performanceL2Bytes", "src/blas/runtime.zig", .function, "fn () usize", "return performance-cluster L2 capacity or fallback"),
    owner("blas.runtime", "cacheLineBytes", "src/blas/runtime.zig", .function, "fn () usize", "return detected cache-line bytes or fallback"),
    owner("blas.runtime", "selectedKernelTier", "src/blas/runtime.zig", .function, "fn () []const u8", "return the admitted ISA tier or specialized build marker"),
    owner("blas.runtime", "configureWorkerThread", "src/blas/runtime.zig", .function, "fn (affinity_ordinal: ?usize) void", "apply supported worker QoS and optional affinity"),

    owner("blas.api.views", "BlasInt", "src/blas/api/views.zig", .type_alias, "const BlasInt = types.BlasInt", "public view dimension and stride integer"),
    owner("blas.api.views", "ComplexF32", "src/blas/api/views.zig", .type_alias, "const ComplexF32 = types.ComplexF32", "supported complex f32 scalar"),
    owner("blas.api.views", "ComplexF64", "src/blas/api/views.zig", .type_alias, "const ComplexF64 = types.ComplexF64", "supported complex f64 scalar"),
    owner("blas.api.views", "Error", "src/blas/api/views.zig", .error_set, "error{ DimensionMismatch, InvalidLength, InvalidStride, InvalidLeadingDimension, BufferTooSmall, WorkspaceTooSmall, AliasingNotAllowed }", "exact structural checked Zig API error set"),
    owner("blas.api.views", "BlasError", "src/blas/api/views.zig", .type_alias, "const BlasError = Error", "backwards-compatible error alias"),
    owner("blas.api.views", "runtime_checks_enabled", "src/blas/api/views.zig", .constant, "const runtime_checks_enabled = true", "enable capacity and alias checks in every optimization mode"),
    owner("blas.api.views", "MatrixTransform", "src/blas/api/views.zig", .nominal_type, "enum { normal, transposed, adjoint }", "logical matrix transform"),
    owner("blas.api.views", "MatrixOperation", "src/blas/api/views.zig", .type_alias, "const MatrixOperation = MatrixTransform", "backwards-compatible transform alias"),
    owner("blas.api.views", "expectScalarType", "src/blas/api/views.zig", .generic_function, "fn (comptime T: type) void", "accept only f32, f64, ComplexF32, or ComplexF64"),
    owner("blas.api.views", "toCoreTranspose", "src/blas/api/views.zig", .function, "fn (transform: MatrixTransform) core.TransposeMode", "map the public transform to the internal transpose mode"),
    owner("blas.api.views", "requiredVectorStorageLength", "src/blas/api/views.zig", .function, "fn (length: BlasInt, stride: BlasInt) Error!usize", "checked strided-vector storage extent"),
    owner("blas.api.views", "requiredMatrixStorageLength", "src/blas/api/views.zig", .function, "fn (row_count: BlasInt, column_count: BlasInt, leading_dimension: BlasInt) Error!usize", "checked column-major matrix storage extent"),
    owner("blas.api.views", "validateVectorStorage", "src/blas/api/views.zig", .function, "fn (data_len: usize, length: BlasInt, stride: BlasInt) Error!void", "validate vector structure and capacity in every optimization mode"),
    owner("blas.api.views", "validateMatrixStorage", "src/blas/api/views.zig", .function, "fn (data_len: usize, row_count: BlasInt, column_count: BlasInt, leading_dimension: BlasInt) Error!void", "validate matrix structure and capacity in every optimization mode"),
    owner("blas.api.views", "optionField", "src/blas/api/views.zig", .generic_function, "fn (options: anytype, comptime name: []const u8, fallback: anytype) @TypeOf(fallback)", "options and fallback are runtime generic values; name is comptime; return options.name when present, otherwise fallback, with result type exactly @TypeOf(fallback)"),
    owner("blas.api.views", "ConstVector", "src/blas/api/views.zig", .generic_function, "fn (comptime T: type) type", "comptime scalar factory for { values: []const T, length: BlasInt, stride: BlasInt = 1 }; check validates structure and capacity in every optimization mode"),
    owner("blas.api.views", "Vector", "src/blas/api/views.zig", .generic_function, "fn (comptime T: type) type", "comptime scalar factory for { values: []T, length: BlasInt, stride: BlasInt = 1 }; asConst preserves storage, length, and stride; check follows ConstVector validation"),
    owner("blas.api.views", "ConstMatrix", "src/blas/api/views.zig", .generic_function, "fn (comptime T: type) type", "comptime scalar factory for column-major { values, row_count, column_count, leading_dimension, operation = .normal }; transposed/adjoint preserve storage shape and set operation; effective counts swap for either non-normal operation"),
    owner("blas.api.views", "Matrix", "src/blas/api/views.zig", .generic_function, "fn (comptime T: type) type", "comptime scalar factory for mutable column-major { values, row_count, column_count, leading_dimension }; asConst preserves fields and sets operation to .normal"),
    owner("blas.api.views", "constVector", "src/blas/api/views.zig", .generic_function, "fn (comptime T: type, values: []const T, options: anytype) Error!ConstVector(T)", "options is a runtime generic value; length defaults to values.len converted to BlasInt, stride defaults to 1; explicit length/stride are forwarded exactly; validates before returning the unchanged slice"),
    owner("blas.api.views", "vector", "src/blas/api/views.zig", .generic_function, "fn (comptime T: type, values: []T, options: anytype) Error!Vector(T)", "options is a runtime generic value; length defaults to values.len converted to BlasInt, stride defaults to 1; explicit length/stride are forwarded exactly; validates before returning the unchanged slice"),
    owner("blas.api.views", "constMatrix", "src/blas/api/views.zig", .generic_function, "fn (comptime T: type, values: []const T, options: anytype) Error!ConstMatrix(T)", "options is a runtime generic value requiring row_count and column_count; leading_dimension defaults to row_count and explicit leading_dimension is forwarded; operation is always the ConstMatrix default .normal; validates before returning the unchanged slice"),
    owner("blas.api.views", "matrix", "src/blas/api/views.zig", .generic_function, "fn (comptime T: type, values: []T, options: anytype) Error!Matrix(T)", "options is a runtime generic value requiring row_count and column_count; leading_dimension defaults to row_count and explicit leading_dimension is forwarded; validates before returning the unchanged slice"),

    owner("blas.api.aliasing", "vectorsExactlyMatch", "src/blas/api/aliasing.zig", .generic_function, "fn (first: anytype, second: anytype) bool", "both parameters are runtime generic values; true exactly when values.ptr, length, and stride all match"),
    owner("blas.api.aliasing", "vectorRange", "src/blas/api/aliasing.zig", .generic_function, "fn (comptime T: type, vector: anytype) views.Error!ByteRange", "T is comptime and vector is runtime generic; returns private ByteRange [values.ptr, values.ptr + requiredVectorStorageLength * @sizeOf(T)) with checked arithmetic"),
    owner("blas.api.aliasing", "matrixRange", "src/blas/api/aliasing.zig", .generic_function, "fn (comptime T: type, matrix: anytype) views.Error!ByteRange", "T is comptime and matrix is runtime generic; returns private ByteRange [values.ptr, values.ptr + requiredMatrixStorageLength * @sizeOf(T)) with checked arithmetic"),
    owner("blas.api.aliasing", "vectorsOverlap", "src/blas/api/aliasing.zig", .generic_function, "fn (comptime T: type, first: anytype, second: anytype) views.Error!bool", "T is comptime and operands are runtime generic; empty ranges never overlap; otherwise uses half-open vector byte ranges"),
    owner("blas.api.aliasing", "vectorMatrixOverlap", "src/blas/api/aliasing.zig", .generic_function, "fn (comptime T: type, vector: anytype, matrix: anytype) views.Error!bool", "T is comptime and operands are runtime generic; empty ranges never overlap; otherwise compares half-open vector and matrix byte ranges"),
    owner("blas.api.aliasing", "matricesOverlap", "src/blas/api/aliasing.zig", .generic_function, "fn (comptime T: type, first: anytype, second: anytype) views.Error!bool", "T is comptime and operands are runtime generic; empty ranges never overlap; otherwise uses half-open matrix byte ranges"),
    owner("blas.api.aliasing", "ensureNoVectorOverlap", "src/blas/api/aliasing.zig", .generic_function, "fn (comptime T: type, first: anytype, second: anytype) views.Error!void", "in every optimization mode, returns AliasingNotAllowed exactly when vectorsOverlap is true"),
    owner("blas.api.aliasing", "ensureNoVectorMatrixOverlap", "src/blas/api/aliasing.zig", .generic_function, "fn (comptime T: type, vector: anytype, matrix: anytype) views.Error!void", "in every optimization mode, returns AliasingNotAllowed exactly when vectorMatrixOverlap is true"),
    owner("blas.api.aliasing", "ensureNoMatrixOverlap", "src/blas/api/aliasing.zig", .generic_function, "fn (comptime T: type, first: anytype, second: anytype) views.Error!void", "in every optimization mode, returns AliasingNotAllowed exactly when matricesOverlap is true"),
    owner("blas.api.aliasing", "ensureNoPartialVectorOverlap", "src/blas/api/aliasing.zig", .generic_function, "fn (comptime T: type, first: anytype, second: anytype) views.Error!void", "in every optimization mode, permits vectorsExactlyMatch and returns AliasingNotAllowed for any other overlap"),

    owner("blas.api.operations", "Error", "src/blas/api/operations.zig", .type_alias, "const Error = views.Error", "checked operation error alias"),
    owner("blas.api.operations", "BlasError", "src/blas/api/operations.zig", .type_alias, "const BlasError = views.BlasError", "backwards-compatible checked operation error alias"),
    owner("blas.api.operations", "matrixVectorMultiplyWorkspaceLength", "src/blas/api/operations.zig", .generic_function, "fn (arguments: anytype) Error!usize", "arguments is one runtime generic value containing matrix; returns matrix.effectiveRowCount() as usize or InvalidLength when negative"),
    owner("blas.api.operations", "matrixMultiplyWorkspaceLength", "src/blas/api/operations.zig", .generic_function, "fn (arguments: anytype) Error!usize", "arguments is one runtime generic value containing result_matrix; returns checked row_count * column_count or InvalidLength for a negative dimension or overflow"),
    owner("blas.api.operations", "swapVectors", "src/blas/api/operations.zig", .generic_function, "fn (arguments: anytype) Error!void", "runtime arguments requires first_vector and second_vector with the same Scalar; validates both and swaps min(lengths); exact alias is allowed and partial overlap is checked in every optimization mode"),
    owner("blas.api.operations", "copyVector", "src/blas/api/operations.zig", .generic_function, "fn (arguments: anytype) Error!void", "runtime arguments requires source_vector and destination_vector with the same Scalar; validates both and copies min(lengths); exact alias is a no-op and partial overlap is checked in every optimization mode"),
    owner("blas.api.operations", "scaleVector", "src/blas/api/operations.zig", .generic_function, "fn (arguments: anytype) Error!void", "runtime arguments requires target_vector and scale: Scalar; validates target_vector then performs target_vector *= scale"),
    owner("blas.api.operations", "scaleVectorInto", "src/blas/api/operations.zig", .generic_function, "fn (arguments: anytype) Error!void", "runtime arguments requires input_vector, result_vector, and scale: Scalar; requires equal lengths; exact input/result alias scales in place and other overlap is checked in every optimization mode"),
    owner("blas.api.operations", "addScaledVector", "src/blas/api/operations.zig", .generic_function, "fn (arguments: anytype) Error!void", "runtime arguments requires source_vector, destination_vector, and scale: Scalar; applies destination += scale * source over min(lengths); exact alias is allowed and partial overlap is checked in every optimization mode"),
    owner("blas.api.operations", "addScaledVectorInto", "src/blas/api/operations.zig", .generic_function, "fn (arguments: anytype) Error!void", "runtime arguments requires equal-length source_vector, input_vector, result_vector, and scale: Scalar; writes result = input + scale * source; result may exactly alias input and other result overlap is checked in every optimization mode"),
    owner("blas.api.operations", "combineVectors", "src/blas/api/operations.zig", .generic_function, "fn (arguments: anytype) Error!void", "runtime arguments requires source_vector, destination_vector, source_scale: Scalar, and destination_scale: Scalar; applies destination = source_scale * source + destination_scale * destination over min(lengths); exact alias is allowed"),
    owner("blas.api.operations", "combineVectorsInto", "src/blas/api/operations.zig", .generic_function, "fn (arguments: anytype) Error!void", "runtime arguments requires equal-length source_vector, input_vector, result_vector, source_scale: Scalar, and input_scale: Scalar; writes result = source_scale * source + input_scale * input; result may exactly alias input"),
    owner("blas.api.operations", "dotProduct", "src/blas/api/operations.zig", .generic_function, "fn (arguments: anytype) Error!@TypeOf(arguments.left_vector).Scalar", "runtime arguments requires same-Scalar left_vector and right_vector; validates both and returns the unconjugated dot product over min(lengths)"),
    owner("blas.api.operations", "conjugatedDotProduct", "src/blas/api/operations.zig", .generic_function, "fn (arguments: anytype) Error!@TypeOf(arguments.left_vector).Scalar", "runtime arguments requires same-Scalar left_vector and right_vector; validates both and returns the left-conjugated dot product over min(lengths)"),
    owner("blas.api.operations", "euclideanNorm", "src/blas/api/operations.zig", .generic_function, "fn (arguments: anytype) Error!core.Real(@TypeOf(arguments.input_vector).Scalar)", "runtime arguments requires input_vector; validates it and returns core.Real(Scalar), f32 for f32/ComplexF32 and f64 for f64/ComplexF64"),
    owner("blas.api.operations", "matrixVectorMultiply", "src/blas/api/operations.zig", .generic_function, "fn (arguments: anytype) Error!void", "runtime arguments requires matrix, input_vector, result_vector and optional product_scale/result_scale of Scalar; computes result = product_scale * op(matrix) * input + result_scale * result with defaults product_scale = one and result_scale = zero; validates shapes and rejects result/input or result/matrix overlap in every optimization mode"),
    owner("blas.api.operations", "matrixVectorMultiplyWithWorkspace", "src/blas/api/operations.zig", .generic_function, "fn (arguments: anytype) Error!void", "runtime arguments uses the matrixVectorMultiply equation with defaults product_scale = one and result_scale = zero; additionally requires workspace: []Scalar of at least effective result length; permits result/input or result/matrix aliasing but rejects workspace overlap in every optimization mode"),
    owner("blas.api.operations", "matrixMultiply", "src/blas/api/operations.zig", .generic_function, "fn (arguments: anytype) Error!void", "runtime arguments requires left_matrix, right_matrix, result_matrix and optional product_scale/result_scale of Scalar; computes result = product_scale * op(left) * op(right) + result_scale * result with defaults product_scale = one and result_scale = zero; validates exact product shape and rejects result/input overlap in every optimization mode"),
    owner("blas.api.operations", "matrixMultiplyWithWorkspace", "src/blas/api/operations.zig", .generic_function, "fn (arguments: anytype) Error!void", "runtime arguments uses the matrixMultiply equation with defaults product_scale = one and result_scale = zero; additionally requires workspace: []Scalar of at least result rows * columns; permits result/input aliasing but rejects workspace/input/result overlap in every optimization mode"),
};

const zynum_root_forwarding = forwardingRows(.zynum, "zynum", zynum_root_declarations);
const zynum_api_forwarding = forwardingRows(.zynum, "zynum.api", api_declarations);
const zynum_blas_root_forwarding = forwardingRows(.zynum_blas, "zynum-blas", zynum_blas_root_declarations);
const zynum_blas_api_forwarding = forwardingRows(.zynum_blas, "zynum-blas.api", api_declarations);
const zynum_dot_blas_root_forwarding = forwardingRows(.zynum_dot_blas, "zynum.blas", zynum_dot_blas_root_declarations);
const zynum_dot_blas_api_forwarding = forwardingRows(.zynum_dot_blas, "zynum.blas.api", api_declarations);

/// Every facade declaration has an explicit canonical-owner forwarding row.
pub const facade_forwarding = zynum_root_forwarding ++
    zynum_api_forwarding ++
    zynum_blas_root_forwarding ++
    zynum_blas_api_forwarding ++
    zynum_dot_blas_root_forwarding ++
    zynum_dot_blas_api_forwarding;

pub const module_instance_relations = [_]ModuleInstanceRelation{
    .{
        .left_surface = .zynum,
        .right_surface = .zynum_dot_blas,
        .coimport_supported = true,
        .nominal_types_equal = true,
        .nominal_signature_types_equal = true,
        .recorded_type_names_equal = true,
        .error_sets_structurally_equal = true,
        .relation = "zynum.blas is the BLAS namespace in the top-level module instance",
    },
    .{
        .left_surface = .zynum_dot_blas,
        .right_surface = .zynum_blas,
        .coimport_supported = false,
        .nominal_types_equal = false,
        .nominal_signature_types_equal = false,
        .recorded_type_names_equal = true,
        .error_sets_structurally_equal = true,
        .relation = "standalone zynum-blas is separately compiled; the current relative-import graph prevents co-import with zynum.blas",
    },
};

fn owner(
    owner_namespace: []const u8,
    declaration_name: []const u8,
    source_path: []const u8,
    kind: DeclarationKind,
    raw_signature: []const u8,
    semantics: []const u8,
) OwnerDeclaration {
    return .{
        .owner_namespace = owner_namespace,
        .declaration_name = declaration_name,
        .source_path = source_path,
        .kind = kind,
        .raw_signature = raw_signature,
        .semantics = semantics,
    };
}

fn forwardingRows(
    comptime target_surface: Surface,
    comptime namespace_path: []const u8,
    comptime declarations: []const []const u8,
) [declarations.len]FacadeForwarding {
    @setEvalBranchQuota(20_000);
    var rows: [declarations.len]FacadeForwarding = undefined;
    for (declarations, 0..) |name, index| {
        const canonical_owner = canonicalOwner(namespace_path, name);
        rows[index] = .{
            .surface = target_surface,
            .namespace_path = namespace_path,
            .declaration_name = name,
            .canonical_owner_namespace = canonical_owner,
            .canonical_declaration_name = name,
            .class = forwardingClass(name),
        };
    }
    return rows;
}

fn canonicalOwner(comptime namespace_path: []const u8, comptime name: []const u8) []const u8 {
    if (std.mem.endsWith(u8, namespace_path, ".api")) {
        if (std.mem.eql(u8, name, "views") or std.mem.eql(u8, name, "aliasing") or std.mem.eql(u8, name, "operations"))
            return "blas.api";
    } else {
        if (std.mem.eql(u8, name, "blas")) return "blas";
        if (std.mem.eql(u8, name, "lapack")) return "lapack";
        if (std.mem.eql(u8, name, "sparse")) return "sparse";
        if (std.mem.eql(u8, name, "explicit")) return "zynum.explicit";
        if (std.mem.eql(u8, name, "execution")) return "zynum.execution";
        if (std.mem.eql(u8, name, "dense")) return "zynum.dense";
        if (std.mem.eql(u8, name, "grid")) return "zynum.grid";
        if (std.mem.eql(u8, name, "fft")) return "zynum.fft";
        if (std.mem.eql(u8, name, "poisson")) return "zynum.poisson";
        if (std.mem.eql(u8, name, "eigensolver")) return "zynum.explicit.eigen";
        if (std.mem.eql(u8, name, "patterns")) return "zynum.patterns";
        if (std.mem.eql(u8, name, "spectral")) return "zynum.spectral";
        if (std.mem.eql(u8, name, "types")) return "blas.types";
        if (std.mem.eql(u8, name, "runtime")) return "blas.runtime";
        if (std.mem.eql(u8, name, "api")) return "blas.api";
    }
    if (isOperation(name)) return "blas.api.operations";
    if (std.mem.eql(u8, name, "BlasInt") or std.mem.eql(u8, name, "ComplexF32") or std.mem.eql(u8, name, "ComplexF64"))
        return "blas.types";
    return "blas.api.views";
}

fn forwardingClass(comptime name: []const u8) FacadeForwardingClass {
    if (std.mem.eql(u8, name, "blas") or
        std.mem.eql(u8, name, "lapack") or
        std.mem.eql(u8, name, "sparse") or
        std.mem.eql(u8, name, "explicit") or
        std.mem.eql(u8, name, "execution") or
        std.mem.eql(u8, name, "dense") or
        std.mem.eql(u8, name, "grid") or
        std.mem.eql(u8, name, "fft") or
        std.mem.eql(u8, name, "poisson") or
        std.mem.eql(u8, name, "eigensolver") or
        std.mem.eql(u8, name, "patterns") or
        std.mem.eql(u8, name, "spectral") or
        std.mem.eql(u8, name, "types") or
        std.mem.eql(u8, name, "runtime") or
        std.mem.eql(u8, name, "api") or
        std.mem.eql(u8, name, "views") or
        std.mem.eql(u8, name, "aliasing") or
        std.mem.eql(u8, name, "operations")) return .namespace_alias;
    if (std.mem.eql(u8, name, "ConstVector") or
        std.mem.eql(u8, name, "Vector") or
        std.mem.eql(u8, name, "ConstMatrix") or
        std.mem.eql(u8, name, "Matrix")) return .function_alias;
    if (std.ascii.isUpper(name[0])) return .type_alias;
    return .function_alias;
}

fn isOperation(comptime name: []const u8) bool {
    inline for (operations_declarations[2..]) |operation| {
        if (std.mem.eql(u8, name, operation)) return true;
    }
    return false;
}

fn namespace(
    id: NamespaceId,
    surface: Surface,
    role: NamespaceRole,
    namespace_path: []const u8,
    owner_namespace: []const u8,
    source_path: []const u8,
    forwarding_path: []const u8,
    forwarding_class: ForwardingClass,
    public_declarations: []const []const u8,
) Namespace {
    return .{
        .id = id,
        .surface = surface,
        .role = role,
        .namespace_path = namespace_path,
        .owner_namespace = owner_namespace,
        .source_path = source_path,
        .nominal_module_instance = if (surface == .zynum_blas) .standalone_blas_module else .top_level_package,
        .forwarding_path = forwarding_path,
        .forwarding_class = forwarding_class,
        .public_declarations = public_declarations,
    };
}

fn closure(
    surface: Surface,
    declaration_path: []const u8,
    kind: ClosureKind,
    signature_fragment: []const u8,
    type_owner_namespace: []const u8,
    source_path: []const u8,
    forwarding_path: []const u8,
    visibility: Visibility,
) SignatureClosure {
    return .{
        .surface = surface,
        .declaration_path = declaration_path,
        .kind = kind,
        .signature_fragment = signature_fragment,
        .type_owner_namespace = type_owner_namespace,
        .source_path = source_path,
        .forwarding_path = forwarding_path,
        .visibility = visibility,
    };
}
