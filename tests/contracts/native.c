// One case per process. Only contract failures return 1. Setup errors return 2.
#include "odintorch.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#define NEED(expr) do { if (!(expr)) { \
    const char *why = ot_last_error(); \
    fprintf(stderr, "setup line %d: %s (%s)\n", __LINE__, #expr, why ? why : "no diagnostic"); \
    exit(2); } } while (0)
#define EXPECT(expr) do { if (!(expr)) { \
    fprintf(stderr, "assertion line %d: %s\n", __LINE__, #expr); failed = 1; } } while (0)
static int failed;
static ot_tensor *owned[64];
static size_t used;
static ot_tensor *take(ot_tensor *t) {
    NEED(t && used < sizeof owned / sizeof *owned);
    owned[used++] = t;
    return t;
}
static ot_tensor *tensor(const double *v, const int64_t *dims, size_t rank, bool grad) {
    return take(ot_tensor_from_f64(v, dims, rank, OT_DTYPE_F64, OT_DEVICE_CPU, 0, grad));
}
static void values(ot_tensor *t, const double *expected, size_t n) {
    double got[16] = {0};
    NEED(n <= 16);
    EXPECT(ot_tensor_dtype(t) == OT_DTYPE_F64);
    EXPECT(ot_tensor_numel(t) == (int64_t)n);
    if (failed) return;
    NEED(ot_tensor_copy_data(t, got, n * sizeof *got));
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(got[i]) || fabs(got[i] - expected[i]) > 1e-10) {
            fprintf(stderr, "element %zu: %.17g expected %.17g\n", i, got[i], expected[i]);
            failed = 1;
        }
    }
}
static void conversion(double v, bool valid, int64_t expected) {
    ot_tensor *x = tensor(&v, NULL, 0, false);
    int64_t got = 123;
    bool ok = ot_tensor_item_i64(x, &got);
    EXPECT(ok == valid);
    EXPECT((ot_last_error() == NULL) == valid);
    if (valid) EXPECT(got == expected);
}
static void nan_case(void) { conversion(NAN, false, 0); }
static void pos_inf(void) { conversion(INFINITY, false, 0); }
static void neg_inf(void) { conversion(-INFINITY, false, 0); }
static void upper(void) { conversion(0x1p63, false, 0); }
static void lower(void) { conversion(nextafter(-0x1p63, -INFINITY), false, 0); }
static void boundaries(void) {
    conversion(-0x1p63, true, INT64_MIN);
    conversion(nextafter(0x1p63, 0), true, INT64_MAX - 1023);
    conversion(-3.75, true, -3);
    conversion(3.75, true, 3);
}
static void vjp(bool mismatch) {
    ot_tensor *x = tensor((double[]){2,-3}, (int64_t[]){2,1}, 2, true);
    ot_tensor *y = take(ot_tensor_mul(x,x));
    ot_tensor *g = tensor((double[]){1,2,3,4,5,6}, (int64_t[]){2,3}, 2, false);
    ot_tensor *good = tensor((double[]){3,4}, (int64_t[]){2,1}, 2, false);
    if (mismatch) {
        bool accepted = ot_tensor_backward_ex(y,g,false,false);
        EXPECT(!accepted);
        EXPECT(ot_last_error() != NULL);
        EXPECT(ot_tensor_has_grad(x) == 0);
        if (failed) return;
    }
    // A rejected seed must leave the graph reusable.
    EXPECT(ot_tensor_backward(y,good));
    if (!failed) values(take(ot_tensor_grad(x)), (double[]){12,-24}, 2);
}
static void bad_seed(void) { vjp(true); }
static void good_seed(void) { vjp(false); }
static void nonleaf(void) {
    ot_tensor *x = tensor((double[]){2}, NULL, 0, true);
    ot_tensor *y = take(ot_tensor_mul(x,x));
    NEED(ot_tensor_is_leaf(y) == 0);
    EXPECT(!ot_tensor_set_requires_grad(y,false));
    EXPECT(ot_last_error() != NULL);
    EXPECT(ot_tensor_requires_grad(y) == 1);
    EXPECT(ot_tensor_backward(y,NULL));
    if (!failed) values(take(ot_tensor_grad(x)), (double[]){4}, 1);
}
static void broadcast(void) {
    ot_tensor *x = tensor((double[]){2,-1}, (int64_t[]){2,1}, 2, true);
    ot_tensor *w = tensor((double[]){3,5,-2}, (int64_t[]){1,3}, 2, true);
    ot_tensor *y = take(ot_tensor_mul(x,w));
    ot_tensor *s = take(ot_tensor_sum_all(y));
    NEED(ot_tensor_backward(s,NULL));
    ot_tensor *gx = take(ot_tensor_grad(x)), *gw = take(ot_tensor_grad(w));
    EXPECT(ot_tensor_rank(gx)==2 && ot_tensor_dim(gx,1)==1);
    EXPECT(ot_tensor_rank(gw)==2 && ot_tensor_dim(gw,0)==1);
    values(gx, (double[]){6,6}, 2);
    values(gw, (double[]){1,1,1}, 3);
}
static void strided(void) {
    double source[] = {1,2,3,4,5,6};
    ot_tensor *x = tensor(source, (int64_t[]){2,3}, 2, true);
    source[0] = -99;
    ot_tensor *t = take(ot_tensor_transpose(x,0,1));
    ot_tensor *y = take(ot_tensor_slice(t,0,0,3,2));
    values(y,(double[]){1,4,3,6},4);
    ot_tensor *z = take(ot_tensor_mul(y,y));
    ot_tensor *s = take(ot_tensor_sum_all(z));
    NEED(ot_tensor_backward(s,NULL));
    values(take(ot_tensor_grad(x)), (double[]){2,0,6,8,0,12},6);
}
static void empty(void) {
    ot_tensor *x = tensor(NULL, (int64_t[]){2,0,3}, 3, false);
    EXPECT(ot_tensor_numel(x)==0);
    EXPECT(ot_tensor_copy_data(x,NULL,0));
    values(take(ot_tensor_sum_dim(x,1,false)), (double[]){0,0,0,0,0,0},6);
}
static void view_lifetime(void) {
    ot_tensor *x = ot_tensor_from_f64((double[]){1,2,3,4}, (int64_t[]){2,2},2,
                                     OT_DTYPE_F64,OT_DEVICE_CPU,0,false);
    NEED(x);
    ot_tensor *view = take(ot_tensor_transpose(x,0,1));
    ot_tensor_free(x);
    values(view,(double[]){1,3,2,4},4);
}
static void *worker(void *result) {
    *(int *)result = ot_last_error()==NULL && ot_grad_enabled();
    return NULL;
}
static void isolation(void) {
    pthread_t thread;
    int ok = 0;
    NEED(ot_set_grad_enabled(false));
    NEED(ot_tensor_rank(NULL)==-1 && ot_last_error()!=NULL);
    NEED(pthread_create(&thread,NULL,worker,&ok)==0);
    NEED(pthread_join(thread,NULL)==0);
    EXPECT(ok);
    EXPECT(ot_last_error()!=NULL);
    EXPECT(!ot_grad_enabled());
    EXPECT(!ot_set_grad_enabled(true));
    EXPECT(ot_grad_enabled());
}
static double objective(double x) {
    return sin(x)*x*x + exp(-x);
}
static void finite_difference(void) {
    double input[] = {-1.2,0,0.3,2.0};
    ot_tensor *x = tensor(input,(int64_t[]){4},1,true);
    ot_tensor *sq = take(ot_tensor_mul(x,x));
    ot_tensor *sn = take(ot_tensor_sin(x));
    ot_tensor *prod = take(ot_tensor_mul(sq,sn));
    ot_tensor *neg = take(ot_tensor_neg(x));
    ot_tensor *e = take(ot_tensor_exp(neg));
    ot_tensor *f = take(ot_tensor_add(prod,e));
    ot_tensor *loss = take(ot_tensor_sum_all(f));
    NEED(ot_tensor_backward(loss,NULL));
    double grad[4];
    NEED(ot_tensor_copy_data(take(ot_tensor_grad(x)),grad,sizeof grad));
    for (int i=0; i<4; ++i) {
        double v=input[i], h=1e-5;
        double fd=(objective(v+h)-objective(v-h))/(2*h);
        EXPECT(isfinite(grad[i]) && fabs(grad[i]-fd)<1e-8);
    }
}
// Proposed additive ABI. Weak linkage keeps the baseline buildable on Linux.
extern bool ot_tensor_clear_grad(ot_tensor *) __attribute__((weak));
static void higher_order(void) {
    if (!ot_tensor_clear_grad) {
        fprintf(stderr,"missing proposed ot_tensor_clear_grad\n");
        failed=1;
        return;
    }
    ot_tensor *x = tensor((double[]){3},NULL,0,true);
    ot_tensor *y = take(ot_tensor_pow_scalar(x,3));
    NEED(ot_tensor_backward_ex(y,NULL,true,true));
    ot_tensor *g = take(ot_tensor_grad(x));
    values(g,(double[]){27},1);
    EXPECT(ot_tensor_requires_grad(g)==1);
    EXPECT(ot_tensor_clear_grad(x));
    EXPECT(ot_tensor_has_grad(x)==0);
    EXPECT(ot_tensor_clear_grad(x));
    if (failed) return;
    // The separately owned first derivative remains usable after clearing.
    EXPECT(ot_tensor_backward(g,NULL));
    if (!failed) values(take(ot_tensor_grad(x)),(double[]){18},1);
    EXPECT(ot_tensor_clear_grad(x));
}
#define CASE(fn) {#fn,fn}
static const struct { const char *name; void (*run)(void); } cases[] = {
    CASE(boundaries), CASE(good_seed), CASE(broadcast), CASE(strided),
    CASE(empty), CASE(view_lifetime), CASE(isolation), CASE(finite_difference),
    CASE(nan_case), CASE(pos_inf), CASE(neg_inf), CASE(upper), CASE(lower),
    CASE(bad_seed), CASE(nonleaf), CASE(higher_order)
};
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    for (size_t i=0; i<sizeof cases/sizeof cases[0]; ++i) {
        if (strcmp(argv[1],cases[i].name)) continue;
        NEED(ot_abi_version()==ODINTORCH_ABI_VERSION);
        cases[i].run();
        while (used) ot_tensor_free(owned[--used]);
        return failed;
    }
    return 2;
}
