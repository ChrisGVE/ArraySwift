# Changelog

All notable changes to ArraySwift will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed: every mistake throws (breaking)
- Everything a caller can get wrong now throws an `NDArrayError`: a wrong shape, axis,
  index, argument or dtype. Before, most mistakes stopped the program, and some returned an
  empty or invented result. NumPy decides what is a mistake: where it raises, ArraySwift
  throws, and where it only warns, ArraySwift returns the same value
- Almost every function, operator and initializer therefore needs `try`. One `try` in front
  covers a whole formula:

  ```swift
  // Before
  let z = (x - x.mean()) / x.std() + NDArray.ones([3])
  // After
  let z = try (x - x.mean()) / x.std() + NDArray.ones([3])
  ```

- Elements are written with a method, because a Swift subscript that can be assigned to
  cannot throw. Reading keeps the subscript:

  ```swift
  // Before
  a[0, 1] = 5
  a[complex: 0, 1] = (real: 1, imag: 2)
  let v = a[0, 1]
  // After
  try a.set(5, at: 0, 1)
  try a.setComplex(at: 0, 1, re: 1, im: 2)
  let v = try a[0, 1]
  ```

- `real`, `imag` and `data` are read-only. They took a buffer of any length, and one of the
  wrong length stopped the program later. Write elements with `set(_:at:)`, or make a new
  array: `try NDArray(shape: a.shape, data: buffer)`
- Without `try`, as they cannot fail: properties, `==`, `copy`, `flatten`, `ravel`,
  `transpose()`, `T`, `squeeze()`, `zerosLike` and its kind, `promoteToComplex`,
  `realPart()`, `imagPart()`, `isnan()`, `isinf()`, `isfinite()`, `argsort()`, `all()`,
  `any()`, a range of flat indices such as `a[1..<3]`, and the initializer from a `[Double]`
- `NDArrayError` has two more cases: `invalidArgument(operation:reason:)` and
  `indexOutOfBounds(index:size:)`. A `switch` over the cases needs them, or a `default`
- `+=`, `-=`, `*=` and `/=` with an array throw if the result has another shape or dtype than
  the left side. `a /= b` turned an int64 array into `.float64`: write `a = try a / b`
- Date arrays throw in functions of numbers, such as `sin`, `sum` and products, and together
  with other dtypes in comparisons, joins and set operations. Their seconds were used as
  numbers
- `floor`, `ceil`, `trunc`, `arctan2`, `mod` and `floorMod` throw for complex arrays, whose
  imaginary part they dropped. Writing a complex element into a real array throws as well
- These returned a value for a mistake and now throw: `concatenate([])`, `stack([])`,
  `geomspace` from or to 0, `percentile` and `quantile` of an empty, complex or bool array
  or outside their range, `ptp` and `sign` of a bool array, `isposinf` and `isneginf` of a
  complex array, `squeeze(axis:)` of an axis that is missing or longer than 1, `expandDims`
  beyond the last axis, `tile` with a negative count, `flatIndex` with fewer indices than
  dimensions, a mask of another shape with the same number of elements, `allclose` for shapes
  that do not broadcast, and `ArrayDType(from:)` with a
  name of no dtype here, such as `float32`, which gave `.float64`
- These stopped the program or gave another result, and now give what NumPy gives:
  `geomspace` between bounds of opposite sign (`NaN` between them), `variance` and `std`
  with a `ddof` as large as the number of elements, `clip` with `min` above `max`,
  `diff(n: 0)`, row and column ranges that reach past the end, negative indices in
  `getReal`, `setReal` and their kind, negative axes in `transpose(axes:)`, and any
  negative length in `reshape`, which is inferred

### Changed: dtypes and values as in NumPy (breaking)
- Operators and methods that take one number now have a form for an `Int`: `+`, `-`, `*`,
  `/`, `+=`, `-=`, `*=`, `/=`, `add`, `subtract`, `multiply`, `divide`, `scalarDivide`,
  `power`, `set(_:at:)` and the comparisons. A literal without a decimal point picks it. An
  `Int` keeps int64 arrays and all their digits, turns bool arrays into int64, and moves
  dates by whole seconds. A `Double` still turns int64 and bool arrays into `.float64`:

  ```swift
  let a = try NDArray(shape: [2], int64Data: [1, 2])
  // Before: [2.0, 3.0], .float64
  // After: [2, 3], .int64
  let next = try a + 1
  // The result of before
  let decimals = try a + 1.0
  ```

- `power` of an int64 or bool array with a negative `Int` throws, as in NumPy. Pass a
  `Double`: `try a.power(-1.0)`
- Comparisons give a `.bool` array instead of a `.float64` one with 1.0 and 0.0, so their
  result is a mask. Subtracting one from another throws, as it does for all `.bool` arrays

  ```swift
  // Before
  let positive = try NDArray(shape: a.shape, boolData: a.greater(0).real.map { $0 != 0 })
  let selected = try a[mask: positive]
  // After
  let selected = try a[mask: a.greater(0)]
  ```

- `logicalAnd`, `logicalOr`, `logicalXor`, `logicalNot`, `all(axis:)` and `any(axis:)` give
  `.bool` arrays for every dtype. They gave `.float64` ones, except for two `.bool` arrays
- A complex number is true if either part is not zero, now also in `all` and `any`, which
  looked at the real part only. In the same way `isnan` and `isinf` hold if they do for
  either part, and `isfinite` if it does for both
- `less`, `lessEqual`, `greater` and `greaterEqual` compare complex numbers by their real
  parts, and by their imaginary parts if those are equal. The imaginary part was ignored,
  also in `equal` and `notEqual` with a number
- The sum of two `.bool` arrays is `.bool` and true where either is, and their product is
  true where both are. Both were `.float64`
- Dates moved by int64 or bool seconds stay dates. They became `.float64`:

  ```swift
  // Before
  let later = try NDArray(shape: dates.shape, dateIntervals: (dates + seconds).real)
  // After
  let later = try dates + seconds
  ```

- `dates + 60` and `dates - 60` give the dates 60 seconds later and earlier. They threw
- `bools += bools`, `bools *= bools`, `dates += seconds` and `dates -= seconds` work, because
  the result now has the dtype of the left side. They threw
- `+=`, `-=`, `*=` and `/=` with one number follow the rule for arrays: with a `Double` they
  throw for int64 and bool arrays, which turned into `.float64`. Write `a = try a * 1.5`
- Complex arrays keep their imaginary part when one number is added, subtracted, multiplied
  or divided by, or divided by them. It was dropped
- `mod`, `floorMod` and `power` of two int64 or bool arrays give int64 and are exact. They
  gave `.float64`, which loses digits above 2^53. The remainder by 0 is then 0 instead of
  `NaN`, and a power that does not fit wraps:

  ```swift
  let base = try NDArray(shape: [2], int64Data: [3, 10])
  let exponent = try NDArray(shape: [1], int64Data: [2])
  // Before: [9.0, 100.0], .float64
  // After: [9, 100], .int64
  let squares = try base.power(exponent)
  ```

- A `floorMod` of `Double` values that is zero has the sign of the divisor
- `cumsum`, `cumprod` and `diff` of an int64 array give int64, are exact, and wrap where a
  result does not fit. They gave `.float64`. Of a bool array, the running totals are int64,
  and `diff` is true between elements that are not equal; it gave -1.0, 0.0 or 1.0:

  ```swift
  let counts = try NDArray(shape: [3], int64Data: [1, 2, 4])
  // Before: [1.0, 3.0, 7.0], .float64
  // After: [1, 3, 7], .int64
  let totals = try counts.cumsum()
  ```

- `sum()`, `prod()` and `mean()` of a whole array give an array without dimensions instead of
  a `Double`. In a formula with other arrays nothing changes. Read a number with `item()`:

  ```swift
  // Before
  let total: Double = try a.sum()
  // After
  let total: Double = try a.sum().item()
  ```

- So the sum, product and mean of a complex array are complex. The imaginary part was dropped.
  `complexSum()`, `complexProd()` and `complexMean()` still give both parts as a pair
- `sum` and `prod` of an int64 or bool array, whole or along an axis, give int64, are exact,
  and wrap where a result does not fit. They gave `.float64`
- Along the only axis of an array, `sum`, `prod`, `mean`, `variance`, `std`, `all` and `any`
  give an array of shape `[]`, not `[1]`. `keepdims: true` still gives `[1]`
- `sum`, `prod`, `min`, `max`, `ptp`, `all` and `any` accept axis 0 of a single number, and
  `mean`, `variance` and `std` do not, all as in NumPy
- `min()`, `max()`, `ptp()`, `median()`, `percentile` and `quantile` of a whole array give an
  array without dimensions as well: `try a.max().item()` is the number of before
- `min`, `max` and `ptp` keep the dtype. They gave `.float64`, in which large int64 values
  lose digits. The smallest and largest date and the percentiles of dates are dates, and the
  range of dates stays a number of seconds:

  ```swift
  // Before
  let last = try NDArray(shape: [1], dateIntervals: [dates.max()])
  // After
  let last = try dates.max()
  ```

- `min`, `max`, `ptp`, `argmin`, `argmax`, `argsort` and `median` order complex numbers by
  their real parts, and by their imaginary parts if those are equal. The imaginary parts were
  ignored, and `ptp` compared the distances from 0. The elements that `min`, `max`, `ptp` and
  `median` give are complex
- `argsort` puts `NaN` last; its place was arbitrary. `argsort`, `argmin` and `argmax` of
  int64 arrays are exact
- `argsort` sorts along the last axis and keeps the shape of the array. It sorted the
  flattened array. Nothing changes for one dimension:

  ```swift
  let a = try NDArray([[3.0, 1.0], [2.0, 0.0]])
  // Before: [3, 1, 2, 0]
  // After: [[1, 0], [1, 0]]
  let order = a.argsort()
  // The result of before
  let flatOrder = a.flatten().argsort()
  ```

- `percentile` and `quantile` can give `NaN` beside an infinity, as in NumPy, because they
  compute with the difference of two neighbours
- `argminArray()` and `argmaxArray()` give an int64 array. Its shape is `[]`, not `[1]`, and so
  is that of `min`, `max` and `ptp` along the only axis of an array
- `diff` of too few elements keeps the dtype, and `cumsum(axis:)` and `cumprod(axis:)` accept
  axis 0 of a single number, which gives an array of one element
- `allclose` broadcasts arrays of different shapes, such as `[2, 1]` and `[3]`. It gave `false`
- Two int64 arrays compare exactly. They went through `Double`, where 2^53 and 2^53 + 1 are
  equal

### Fixed
- Writing a scalar with `set(_:at:)`, `booleanSet`, `maskSet` or `setReal` no longer
  turns the array into `.float64`: complex arrays keep their imaginary data, and int64
  and bool arrays keep their dtype. An int64 array truncates the value toward zero
- `mean()`, `variance()` and `std()` of an empty array return `NaN`; `min()`, `max()`,
  `argmin()` and `argmax()` throw instead of reading undefined data
- `arctanh()` of a complex array returns a complex result
- `arctan2(_:)` broadcasts its operands; it could read past the end of the smaller one
- `swapaxes` and `moveaxis` validate their axes, and `swapaxes` accepts negative ones
- `cumsum(axis:)` and `cumprod(axis:)` no longer crash along an axis of length 0
- FFT falls back to the direct transform for lengths that vDSP refuses
- Broadcasting two int64 arrays of different shapes no longer crashes
- `copy`, `transpose`, `swapaxes`, `moveaxis`, `concatenate`, `stack`, `split`, `tile`,
  `repeat`, `flip`, `roll` and `diag` keep the dtype of int64, bool and date arrays instead
  of returning `.float64`; joining bool with int64 gives int64
- `/` between two int64 arrays gives `.float64` and keeps the fraction, as in NumPy: 7 / 2
  is `3.5`, and a zero divisor gives an infinity or `NaN` instead of stopping the program.
  **This changes results** for code that relied on whole quotients: use `floorDivide`,
  which rounds down (-7 by 2 gives -4) where `/` dropped the fraction
- Dividing an array by one number rounds correctly: 8.3 / 3 was off in the last digit,
  because the number's reciprocal was used
- Dividing complex numbers by very large or very small ones gives the quotient. It went
  through the square of the divisor, which is too large above about 1e154 and too small below
  about 1e-154. Dividing by 0 gives infinities or `NaN` as in NumPy
- `split` returns one piece more than there are indices, following Python slices: pieces
  can be empty, and negative or too large indices work
- `eye` and `identity` return the requested dtype for int64 and bool
- `arange` no longer ends with a false `0` for some fractional steps
- `geomspace` accepts two negative bounds, and returns both bounds exactly
- `allclose` compares complex values by modulus, and no longer accepts `NaN`, opposite
  infinities, or a number against infinity
- `sign`, `median`, `percentile`, `quantile`, `min`, `max`, `ptp` and `angle` return `NaN`
  for data that contains it; `argmin` and `argmax` give the position of the first one
- `sign` of a complex value with one infinite part gives the unit on that axis
- Complex `arccosh` returns the principal value in the left half-plane, and the other
  complex inverse functions are correct on their branch cuts
- `keepdims` on a one-dimensional array gives shape `[1]`, not `[1, 1]`
- `tile` with a count of 0 gives an empty axis, and `roll` accepts an empty axis
- `logicalAnd`, `logicalOr` and `logicalXor` broadcast two bool arrays. They returned a
  wrong result for shapes such as `[2, 3]` and `[3, 2]`, which now throw
- `matmul` accepts matrices with a dimension of length 0

### Added
- `power` supports complex bases and exponents, on the principal branch
- `floorDivide(_:)`, NumPy's `//`: int64 for int64 and bool arrays, `.float64` otherwise.
  It throws for complex and date arrays, and for shapes that do not broadcast
- `item(_:)`, `int64Item(_:)` and `complexItem(_:)` read one element as a `Double`, an
  `Int64` or a `(real:, imag:)` pair, as NumPy's `item` does. Without an index the array must
  hold exactly one element
- `argsort(axis:)` sorts along any axis, also as a free function
- `argmin(axis:)` and `argmax(axis:)` give the positions of the smallest and largest elements
  along an axis, as an int64 array, also as free functions
- `median(axis:)`, `percentile(_:axis:)` and `quantile(_:axis:)`, also as free functions
- `keepdims:` for `argmin`, `argmax`, `median`, `percentile`, `quantile`, `ptp`, `all` and
  `any`, also in their free functions

### Changed
- Broadcasting reads operands with strides instead of expanding them first, for real
  arithmetic, `power`, `mod`, `floorMod` and comparisons. Adding a `[1000]` row to a
  `[1000, 1000]` array is about 25 times faster
- `power` uses vForce for fractional exponents, about 8 times faster; whole-number
  exponents keep their exact results
- `cumsum(axis:)` and `cumprod(axis:)` make a single pass over the array
- Writing one element no longer copies the whole array, for any dtype, and reading one
  element of an int64 or bool array no longer converts the whole array
- Complex and int64 arithmetic, logical operations, complex comparisons and `where` also
  broadcast without expanding their operands
- `transpose`, `concatenate` and `tile` copy blocks of memory and are at least 30 times
  faster for a 500 by 500 array
- Reductions, math functions and products on int64 and bool arrays take linear instead of
  quadratic time
- `fft2`, `ifft2`, `fftn` and `ifftn` build one vDSP setup per axis
- `max()` and `min()` check for `NaN` first, which about doubles their time

## [0.2.0] - 2026-05-29

### Added

#### Advanced Indexing (`NDArrayIndexing.swift`)
- `normalizeIndex(_:size:)`: public helper to convert negative indices (NumPy wrapping)
- `subscript(_:)`, `subscript(_:_:)`, `subscript(_:_:_:)`, `subscript([Int])`: all
  integer element subscripts now accept negative indices (wraps from end of axis)
- `subscript(mask:)` → `NDArray`: boolean gather — selects elements where a `.bool`
  NDArray is non-zero, returns a 1-D result preserving the source dtype
- `maskSet(_:value:)` / `booleanSet(_:to:)`: boolean scatter setter for `Double` scalars
- `booleanSetInt64(_:to:)`: boolean scatter for `.int64` arrays
- `booleanIndex(_:)`: named-function form of the boolean-gather subscript
- `subscript(indices:[Int])`: fancy (gather) indexing — collects elements at given flat
  indices (negative indices supported, repeats allowed)
- `subscript(ndIndices:NDArray)`: fancy indexing via a `.int64` NDArray index list

#### Set Operations (`NDArraySetOps.swift`)
- `NDArray.intersect1d(_:_:)`: sorted unique elements common to both arrays
- `NDArray.union1d(_:_:)`: sorted unique elements from either array
- `NDArray.setdiff1d(_:_:)`: sorted unique elements in `a` absent from `b`
- `NDArray.setxor1d(_:_:)`: sorted unique elements in exactly one of the arrays
- `NDArray.in1d(_:_:)`: membership test, returns `.bool` NDArray
- All set operations support `.float64` and `.int64` dtypes

#### FFT Family (`NDArrayFFT.swift`)
- `NDArray.fft(_:)`: 1-D complex DFT (forward, unnormalised), complex128 in/out
- `NDArray.ifft(_:)`: 1-D inverse DFT (normalised by 1/n)
- `NDArray.rfft(_:)`: 1-D real→complex DFT, returns `n/2+1` non-redundant bins
- `NDArray.fft2(_:)` / `NDArray.ifft2(_:)`: 2-D DFT via sequential row+column passes
- `NDArray.fftn(_:)` / `NDArray.ifftn(_:)`: N-D DFT via repeated 1-D passes
- `NDArray.fftfreq(_:d:)`: sample-frequency array for interpreting DFT output bins
- Uses `vDSP_DFT_zop_CreateSetupD` for SIMD-accelerated O(N log N) at power-of-2
  lengths; exact O(N²) direct DFT fallback for arbitrary lengths

#### Multi-Dtype Support
- `ArrayDType` cases: `.int64` (signed 64-bit), `.bool` (UInt8 0/1), `.date` (TimeInterval)
- `ArrayStorage` enum: type-safe backing union (`float64`, `int64`, `bool`, `complex128`, `date`)
- Typed initializers: `NDArray(shape:int64Data:)`, `NDArray(shape:boolData:)`, `NDArray(shape:dates:)`, `NDArray(shape:dateIntervals:)`
- Typed accessors: `.int64Data`, `.boolData`, `.dateIntervals` (return `nil` for wrong dtype)
- Factory methods: `NDArray.boolArray(shape:values:)`, `NDArray.int64Array(shape:values:)`
- `NDArrayError.dtypeMismatch(operation:lhs:rhs:)` for invalid dtype combinations

#### NumPy Promotion Rules
- `ArrayDType.promote(_:_:)`: bool < int64 < float64 < complex128 promotion table
- `ArrayDType.promoteOrNil(_:_:)`: returns `nil` when date is involved
- `ArrayDType.isInteger` property for bool and int64 dtypes
- Binary arithmetic ops (`+`, `-`, `*`, `/`) automatically promote operands to common dtype

#### Int64 Dtype
- Exact integer arithmetic with wrapping overflow (`&+`, `&-`, `&*`) semantics
- `NDArray.argmaxArray()` → scalar-shape int64 NDArray (array-returning argmax)
- `NDArray.argminArray()` → scalar-shape int64 NDArray (array-returning argmin)
- `NDArray.argsort()` → 1-D int64 NDArray of sort indices (stable sort)

#### Bool Dtype
- `logicalAnd`/`logicalOr`/`logicalXor`/`logicalNot` return `.bool` NDArray when both operands are `.bool`
- `isnan()`, `isinf()`, `isfinite()`, `isposinf()`, `isneginf()` now return `.bool` NDArrays
- `zeros(_:dtype:.bool)` and `ones(_:dtype:.bool)` factory support

#### Date Dtype
- `NDArray.addInterval(_:)` throws — adds `TimeInterval` seconds to each date element
- `NDArray.subtractDates(_:)` throws — subtracts date arrays → float64 duration array
- `NDArray.addArray(_:)` throws — enforces date cannot mix with other dtypes in arithmetic
- Comparison ops (`equal`, `less`, etc.) work on date arrays via `real` accessor

### Changed
- `NDArray.dtype` is now a computed property derived from `ArrayStorage` (no stored `dtype` field)
- `NDArray.real` and `NDArray.imag` are now computed-property shims over `ArrayStorage`
  — existing float64 and complex128 code is fully backward compatible
- `zeros(_:dtype:)` and `ones(_:dtype:)` extended to handle all five dtypes
- `full(_:value:dtype:)` extended to handle all five dtypes
- `broadcast()` and `broadcastTo()` visibility changed from `private` to `internal`
- `reshape`, `flatten`, `squeeze` preserve original `ArrayStorage` (no silent float64 promotion)

### Breaking Changes
- `NDArray.dtype` can no longer be assigned directly — it derives from storage
- `NDArray.real` setter for int64/bool arrays promotes storage to float64 (consistent with NumPy `astype` behavior)
- Arrays constructed via `init(shape:dtype:real:imag:)` with `.int64` or `.bool` dtype still
  store as float64 (use `init(shape:int64Data:)` / `init(shape:boolData:)` for typed storage)

### Added
- `NDArrayError` enum with cases for common failure modes (invalid shape, axis, broadcast, dtype)
- Centralized `normalizeAxis` helper supporting negative axis indexing across all APIs
- `.T` computed property as shorthand for `transpose()`
- Reshape with `-1` dimension inference (one unknown dimension inferred from total size)
- `keepdims` parameter for axis reductions: `sum`, `prod`, `mean`, `variance`, `std`, `min`, `max`
- `cumsum(axis:)`, `cumprod(axis:)`, `diff(n:axis:)` with shape-preserving axis parameter
- `ptp(axis:)` for peak-to-peak range along an axis
- `allclose` static method and free function for tolerance-based array comparison
- `meshgrid` `indexing` parameter supporting `"xy"` (Cartesian) and `"ij"` (matrix) conventions
- `realPart()`, `imagPart()`, `conjugate()` utility methods
- `isNonZero(at:)` helper for complex truthiness checks
- Complex broadcasting for all arithmetic operations (add, subtract, multiply, divide)
- Complex support for `dot`, `matmul`, `inner`, `outer`
- Complex support for `log2`, `log10`, `log1p`, `expm1`, `arcsin`, `arccos`, `arctan`
- Complex support for `diag` (both creation and extraction)
- DocC guide articles: NumPy Compatibility, Platform Support, Thread Safety, API Stability
- CI workflow for documentation generation
- CONTRIBUTING.md with development guidelines
- 41 new tests (148 total, up from 107) including NumPy cross-validation tests

### Changed
- Shape/real/imag properties now have `internal(set)` access (read-only from outside the module)
- Initializers validate shape product matches data count
- Nested array initializers detect ragged arrays
- Complex equality (`equal`/`notEqual`) now checks both real and imaginary parts
- Logical operations treat complex elements as non-zero when either part is non-zero
- `where` operation preserves complex dtype in output
- `broadcastTo` now propagates imaginary parts for complex arrays
- Axis reductions optimized to use direct index arithmetic instead of per-slice allocations
- Variance/std use two-pass algorithm with `ddof` validation
- Comprehensive DocC comments added to all public APIs

### Fixed
- Complex `diag` no longer silently drops imaginary parts
- `fatalError` in broadcast replaced with `precondition` for better diagnostics

## [0.1.0] - 2026-01-17

### Added

#### Core
- `NDArray` type with shape, dtype, and split real/imaginary storage
- `ArrayDType` enum supporting `float64` and `complex128` data types
- Row-major (C-style) memory layout with computed strides
- `Equatable`, `CustomStringConvertible`, and `CustomDebugStringConvertible` conformances

#### Array Creation
- `zeros`, `ones`, `full`, `empty` - filled arrays
- `eye`, `identity`, `diag` - identity and diagonal matrices
- `arange`, `linspace`, `logspace`, `geomspace` - sequences
- `random`, `randn`, `randint` - random arrays
- `zerosLike`, `onesLike`, `emptyLike`, `fullLike` - shape-matching arrays
- `complexArray`, `fromPolar`, `fromInterleaved` - complex array creation
- `meshgrid` - coordinate matrices
- Convenience initializers from Swift arrays (1D, 2D, 3D)

#### Array Manipulation
- `reshape`, `flatten`, `ravel` - shape changes
- `transpose`, `T`, `swapaxes`, `moveaxis` - axis reordering
- `squeeze`, `expandDims` - dimension adjustment
- `concatenate`, `stack`, `split` - combining and splitting
- `tile`, `repeat` - tiling
- `flip`, `roll` - element reordering
- `copy` - deep copy

#### Mathematical Functions
- Trigonometric: `sin`, `cos`, `tan`, `arcsin`, `arccos`, `arctan`, `arctan2`
- Hyperbolic: `sinh`, `cosh`, `tanh`, `arcsinh`, `arccosh`, `arctanh`
- Exponential/logarithmic: `exp`, `log`, `log2`, `log10`, `log1p`, `expm1`
- Power: `sqrt`, `square`, `power`
- Rounding: `floor`, `ceil`, `round`, `trunc`
- Other: `abs`, `sign`, `clip`
- Complex: `angle`, `conjugate`, `csqrt`, `clog`

#### Arithmetic Operations
- Element-wise: `+`, `-`, `*`, `/` operators
- Scalar operations with Double
- Compound assignment: `+=`, `-=`, `*=`, `/=`
- Unary negation
- Broadcasting support for binary operations
- Full complex number arithmetic

#### Reduction Operations
- Basic: `sum`, `prod`, `mean`
- Statistics: `variance`, `std`, `median`, `percentile`, `quantile`
- Min/max: `min`, `max`, `argmin`, `argmax`, `ptp`
- Cumulative: `cumsum`, `cumprod`, `diff`
- Boolean: `all`, `any`
- Axis-based reductions for all operations
- Complex number support for reductions

#### Linear Algebra
- `dot` - generalized dot product (1D, 2D, mixed dimensions)
- `matmul` - matrix multiplication with vDSP optimization
- `cross` - 3D vector cross product
- `inner`, `outer` - inner and outer products

#### Comparison and Logic
- Element-wise: `equal`, `notEqual`, `less`, `lessEqual`, `greater`, `greaterEqual`
- Scalar comparisons
- Special values: `isnan`, `isinf`, `isfinite`, `isposinf`, `isneginf`
- Logical: `logicalAnd`, `logicalOr`, `logicalXor`, `logicalNot`
- `where` - conditional element selection

#### Subscript Access
- Single element: `arr[i]`, `arr[row, col]`, `arr[d0, d1, d2]`
- N-dimensional: `arr[[i, j, k]]`
- Row/column slices: `arr[row: i]`, `arr[col: j]`
- Range slices: `arr[0..<5]`, `arr[0..<2, 1..<3]`
- Complex element access: `arr[complex: i]`

### Performance
- vDSP acceleration for vectorized operations
- Split complex storage for optimal vDSP_zD* function compatibility
- Efficient memory layout with contiguous storage

### Dependencies
- Swift 5.9+
- iOS 15+ / macOS 12+
- Apple Accelerate framework
