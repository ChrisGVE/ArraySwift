# NumPy Compatibility

A summary of what ArraySwift implements relative to NumPy, and known limitations.

## Overview

ArraySwift is inspired by NumPy but is not a drop-in replacement. This document lists what is implemented, what differs, and what is not yet available.

## Supported Data Types

| NumPy dtype | ArraySwift | Notes |
|---|---|---|
| `float64` | `ArrayDType.float64` | Default type |
| `complex128` | `ArrayDType.complex128` | Split storage (real/imag arrays) |
| `int64` | `ArrayDType.int64` | Exact integer storage |
| `bool` | `ArrayDType.bool` | Truth values, such as the result of a comparison |
| `datetime64` | `ArrayDType.date` | Seconds since the reference date. Whole numbers move a date by as many seconds |
| `timedelta64` | `ArrayDType.float64` | The difference of two dates, in seconds |
| `float32`, other `int*` | Not supported | |

## Implemented Features

### Array Creation
- `zeros`, `ones`, `full`, `empty` -- with dtype parameter
- `arange`, `linspace`, `logspace`, `geomspace`
- `eye`, `identity`, `diag` (with complex support)
- `random`, `randn`, `randint`
- `meshgrid` (with `indexing` parameter: "xy" and "ij")
- `zerosLike`, `onesLike`, `fullLike`, `emptyLike`

### Array Manipulation
- `reshape` (supports -1 inference)
- `flatten`, `ravel`
- `transpose`, `.T` shorthand
- `squeeze`, `expandDims`, `swapaxes`, `moveaxis`
- `concatenate`, `stack`, `split`
- `tile`, `repeat`, `flip`, `roll`

### Mathematical Functions
- Trigonometric: `sin`, `cos`, `tan`, `arcsin`, `arccos`, `arctan`, `arctan2`
- Hyperbolic: `sinh`, `cosh`, `tanh`, `arcsinh`, `arccosh`, `arctanh`
- Exponential/Log: `exp`, `log`, `log2`, `log10`, `log1p`, `expm1`
- Other: `sqrt`, `square`, `abs`, `sign`, `clip`, `round`, `floor`, `ceil`, `trunc`, `floorDivide`, `mod` (`fmod`), `floorMod` (`%`)
- Complex: `conjugate`, `realPart`, `imagPart`, `csqrt`, `clog`, `angle`
- All trig/log functions support complex arrays

### Reductions
- `sum`, `prod`, `mean`, `variance`, `std` (with `axis` and `keepdims`)
- Reducing a whole array gives an array without dimensions, which goes into a formula as it is. `try a.sum().item()` reads the number
- `sum`, `prod`, `cumsum` and `cumprod` of `int64` and `bool` arrays give `int64` and are exact. A result that does not fit wraps
- `min`, `max`, `ptp`, `all`, `any`, `median`, `percentile`, `quantile` (with `axis` and `keepdims`)
- `argsort` along the last axis, or with `axis` along another one. `a.flatten().argsort()` is NumPy's `axis=None`. Equal elements stay in order, as with `kind="stable"`
- `argmin`, `argmax` (with `axis` and `keepdims`). Along an axis they give an `int64` array of positions on that axis
- `cumsum`, `cumprod`, `diff` (with `axis` parameter)
- `min`, `max` and `ptp` keep the dtype, except that the range of dates is a number of seconds. The percentiles of dates are dates
- Complex numbers are ordered by their real parts, and by their imaginary parts if those are equal. `NaN` comes last in `argsort`, and is the result of `min`, `max`, `ptp`, `median` and percentiles if there is one
- `allclose` for tolerance-based comparison, with broadcasting

### Linear Algebra
- `dot`, `matmul`, `inner`, `outer`, `cross` (with complex support)

### Power
- `power` with a scalar or array exponent, including complex bases and exponents (principal branch)

### Arithmetic
- `+`, `-`, `*`, `/` between arrays, and between an array and one number
- One number is an `Int` or a `Double`, as in NumPy's `a + 1` and `a + 1.0`. An `Int` keeps `int64` arrays exact, turns `bool` arrays into `int64` and moves dates by whole seconds. A `Double` turns `int64` and `bool` arrays into `float64`
- The sum of two `bool` arrays is true where either is, and their product where both are. They have no difference
- `+=`, `-=`, `*=`, `/=` throw if the result has another shape or dtype than the array on the left, such as `a /= b` for `int64` arrays
- `floorDivide`, `mod`, `floorMod` and `power` keep whole numbers exact. Dividing one by 0 gives 0, and a result that does not fit wraps

### Comparisons
- `equal`, `notEqual`, `less`, `lessEqual`, `greater`, `greaterEqual` for NumPy's `==`, `!=`, `<`, `<=`, `>`, `>=`, because `==` tells here whether two whole arrays are the same
- The result is a `.bool` array, which is a mask: `try a[mask: a.greater(0)]`
- Complex numbers are ordered by their real parts, and by their imaginary parts if those are equal

### Logic
- `logicalAnd`, `logicalOr`, `logicalXor`, `logicalNot`, `isnan`, `isinf`, `isfinite`, `isposinf`, `isneginf`, all with a `.bool` result
- Every value but zero is true, also `NaN`. A complex number is true if either part is not zero

### Indexing
- Negative indices, boolean masks (`a[mask: m]`) and integer index lists (`a[indices: [0, 2]]`)
- `a[0, 1]` reads an element, and `a.set(5, at: 0, 1)` writes one
- `a.item()` reads the only element of an array as a `Double`, `int64Item()` as an exact `Int64`, and `complexItem()` as a pair. With indices they read any element
- Writing a scalar keeps the array's dtype

### Set Operations
- `intersect1d`, `union1d`, `setdiff1d`, `setxor1d`, `in1d`

### Fourier Transforms
- `fft`, `ifft`, `rfft`, `fft2`, `ifft2`, `fftn`, `ifftn`, `fftfreq`

### Broadcasting
- Full broadcasting support for every dtype

## Errors

Where NumPy raises an exception, ArraySwift throws an ``NDArrayError``. Where NumPy only warns, ArraySwift returns the same value without an error.

| Mistake | NumPy | ArraySwift |
|---|---|---|
| Wrong number of elements for a shape, also a negative dimension if the elements are given | `ValueError` | ``NDArrayError/invalidShape(shape:dataCount:)`` |
| Shapes that do not broadcast | `ValueError` | ``NDArrayError/broadcastFailure(shapes:)`` |
| Shapes that do not fit a product, a join or a mask | `ValueError`, `IndexError` | ``NDArrayError/shapeMismatch(operation:shapes:)`` |
| An axis that does not exist | `AxisError` | ``NDArrayError/invalidAxis(axis:ndim:)`` |
| An index that does not exist | `IndexError` | ``NDArrayError/indexOutOfBounds(index:size:)`` |
| A dtype the function does not support, also dates with a single number | `TypeError` | ``NDArrayError/unsupportedDtype(operation:dtype:)`` |
| An array of dates together with an array of numbers | `TypeError` | ``NDArrayError/dtypeMismatch(operation:lhs:rhs:)`` |
| The minimum or a percentile of nothing | `ValueError`, `IndexError` | ``NDArrayError/insufficientSize(operation:size:requirement:)`` |
| A negative dimension in `zeros` and its kind, a result too large for the memory, or any other argument out of its range | `ValueError`, `OverflowError` | ``NDArrayError/invalidArgument(operation:reason:)`` |
| `log(-1)`, `1 / 0`, `std` with too large a `ddof` | `RuntimeWarning` | `NaN` or infinity |

## Known Differences from NumPy

1. **No view semantics**: All operations create copies. Reshape, transpose, and slicing allocate new arrays.
2. **Limited dtypes**: Only the dtypes listed above are supported. Two `bool` arrays give `int64` in `floorDivide`, `mod`, `floorMod` and `power`, where NumPy gives `int8`.
3. **Some results are Swift values**: `variance()` and `std()` of a whole array return a `Double`, `argmin()` and `argmax()` an `Int`, and `all()`, `any()` and `allclose` a `Bool`.
4. **Flat fancy indexing**: Masks and index lists select from the flattened array and return a 1-D array.
5. **No negative step slicing**: Only forward ranges are supported.
6. **Floor division is a function**: `//` starts a comment in Swift, so NumPy's `a // b` is `try a.floorDivide(b)`. For `a // 2` with an `int64` array, pass `try NDArray(shape: [1], int64Data: [2])`: `NDArray([2])` holds a `Double`, and the result is then `.float64`. `/` gives decimals for `int64` arrays, as in NumPy.
7. **Elements are written with a method**: NumPy's `a[0, 1] = 5` is `try a.set(5, at: 0, 1)`, because a Swift subscript that can be assigned to cannot throw. For the same reason `real`, `imag` and `data` are read-only: `a.real = b` is `a = try NDArray(shape: a.shape, data: b)`.
8. **Dates are `Double` values**: They keep fractions of a second and are exact up to 2^53 seconds. A percentile between two dates is not cut to a whole number of a unit. Moving a date out of the range of an `int64` does not throw.
9. **Powers of complex numbers with an infinite or `NaN` part** can be `NaN` where NumPy gives a number or an infinity.
10. **`power(0.5)` is not a square root**: It gives infinity for negative infinity and 0 for -0.0, as NumPy does for an array of exponents. For the single number 0.5 NumPy takes the square root, which gives `NaN` and -0.0. Use `sqrt()` for that.
11. **Products of complex numbers that overflow or hold an infinity**: `prod`, `cumprod`, `square` and `power` can give `NaN` in a part where NumPy gives an infinity, and an infinity where NumPy gives a very large number. Each part is the sum or difference of two products. Here both products are rounded first, and two of them that overflow in opposite directions leave `NaN`, while NumPy rounds only once for one of them. In `dot` and `matmul` it can be the other way around: NumPy gives `NaN` where ArraySwift gives an infinity or a number. `*` and `/` give the same values as NumPy.

## Not Implemented

- `inv`, `solve`, `svd`, `eig`, `qr`, `cholesky`, `det` (linear algebra decompositions)
- Signal processing beyond the Fourier transforms
- `sort`, `searchsorted`, `unique`
- `nan*` reduction variants (`nanmean`, `nansum`, etc.)
- `.npy`/`.npz` file I/O
- Structured/record dtypes
- Advanced RNG with seeding and distributions
