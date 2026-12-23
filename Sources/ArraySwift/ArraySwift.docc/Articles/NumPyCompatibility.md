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
| `bool` | `ArrayDType.bool` | Used for masks |
| `datetime64` | `ArrayDType.date` | Seconds since the reference date |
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
- Other: `sqrt`, `square`, `abs`, `sign`, `clip`, `round`, `floor`, `ceil`, `trunc`
- Complex: `conjugate`, `realPart`, `imagPart`, `csqrt`, `clog`, `angle`
- All trig/log functions support complex arrays

### Reductions
- `sum`, `prod`, `mean`, `variance`, `std` (with `axis` and `keepdims`)
- `min`, `max`, `argmin`, `argmax` (with `axis` and `keepdims`)
- `all`, `any`, `ptp`, `median`, `percentile`, `quantile`
- `cumsum`, `cumprod`, `diff` (with `axis` parameter)
- `allclose` for tolerance-based comparison

### Linear Algebra
- `dot`, `matmul`, `inner`, `outer`, `cross` (with complex support)

### Power
- `power` with a scalar or array exponent, including complex bases and exponents (principal branch)

### Indexing
- Negative indices, boolean masks (`a[mask: m]`) and integer index lists (`a[indices: [0, 2]]`)
- Writing a scalar keeps the array's dtype

### Set Operations
- `intersect1d`, `union1d`, `setdiff1d`, `setxor1d`, `in1d`

### Fourier Transforms
- `fft`, `ifft`, `rfft`, `fft2`, `ifft2`, `fftn`, `ifftn`, `fftfreq`

### Broadcasting
- Full broadcasting support for every dtype

## Known Differences from NumPy

1. **No view semantics**: All operations create copies. Reshape, transpose, and slicing allocate new arrays.
2. **Comparisons return floats**: Comparison operations return `.float64` arrays with 0.0/1.0, not `.bool`.
3. **Limited dtypes**: Only the dtypes listed above are supported.
4. **Global reductions**: `sum()`, `mean()`, `prod()` return `Double` for real arrays. Use `complexSum()` etc. for complex scalar results.
5. **Flat fancy indexing**: Masks and index lists select from the flattened array and return a 1-D array.
6. **No negative step slicing**: Only forward ranges are supported.
7. **Integer division**: `/` between two `int64` arrays drops the fraction and returns `int64`; NumPy returns `float64`. A zero divisor stops the program. To keep the fraction, divide by a `Double`, or build one operand as `.float64` from its `real` values.

## Not Implemented

- `inv`, `solve`, `svd`, `eig`, `qr`, `cholesky`, `det` (linear algebra decompositions)
- Signal processing beyond the Fourier transforms
- `sort`, `searchsorted`, `unique`
- `nan*` reduction variants (`nanmean`, `nansum`, etc.)
- `.npy`/`.npz` file I/O
- Structured/record dtypes
- Advanced RNG with seeding and distributions
