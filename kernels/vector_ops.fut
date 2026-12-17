-- Data-parallel elementwise kernels compiled by the Futhark C backend.
-- The generated library is wrapped by futhark/futhark.odin.

entry vector_add (n: i64) (xs: [n]f32) (ys: [n]f32) : [n]f32 =
  map2 (\x y -> x + y) xs ys

entry saxpy (alpha: f32) (n: i64) (xs: [n]f32) (ys: [n]f32) : [n]f32 =
  map2 (\x y -> alpha * x + y) xs ys

entry row_sum (m: i64) (n: i64) (xss: [m][n]f32) : [m]f32 =
  map (\xs -> f32.sum xs) xss

entry matmul_f32 (m: i64) (k: i64) (n: i64) (a: [m][k]f32) (b: [k][n]f32) : [m][n]f32 =
  map (\a_row -> map (\b_col -> f32.sum (map2 (*) a_row b_col)) (transpose b)) a
