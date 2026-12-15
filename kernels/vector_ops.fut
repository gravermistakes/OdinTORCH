-- Data-parallel elementwise kernels compiled by the Futhark C backend.
-- The generated library is wrapped by futhark/futhark.odin.

entry vector_add (n: i64) (xs: [n]f32) (ys: [n]f32) : [n]f32 =
  map2 (\x y -> x + y) xs ys

entry saxpy (alpha: f32) (n: i64) (xs: [n]f32) (ys: [n]f32) : [n]f32 =
  map2 (\x y -> alpha * x + y) xs ys
