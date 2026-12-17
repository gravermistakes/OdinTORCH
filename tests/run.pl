#!/usr/bin/env perl
use strict;
use warnings;
use Test::More;
use JSON::PP qw(decode_json);
use Getopt::Long qw(GetOptions);
use Cwd qw(abs_path);
use File::Basename qw(dirname);

my $backend = 'all';
GetOptions('backend=s' => \$backend) or die "Usage: $0 [--backend all|c|multicore|native]\n";
die "Invalid --backend '$backend' (expected all|c|multicore|native)\n"
    unless $backend =~ /^(all|c|multicore|native)$/;

my $root = abs_path(dirname(dirname(__FILE__)));
chdir $root or die "chdir $root: $!";

my $odin   = $ENV{ODIN}   || 'odin';
my $python = $ENV{PYTHON} || 'python3';
my $cc     = $ENV{CC}     || 'cc';
my $lt_lib = $ENV{LIBTORCH_ROOT} ? "$ENV{LIBTORCH_ROOT}/lib" : '';

sub is_nan {
    my ($x) = @_;
    return $x != $x;
}

sub is_inf {
    my ($x) = @_;
    return !$x ? 0 : (abs($x) == 9**9**9);
}

sub is_finite {
    my ($x) = @_;
    return defined($x) && !is_nan($x) && !is_inf($x);
}

sub is_neg_zero {
    my ($x) = @_;
    return $x == 0 && sprintf("%g", $x) eq '-0';
}

sub compare_observations {
    my ($got, $exp, %opts) = @_;
    my $nan_eq            = $opts{nan_eq}            || 0;
    my $check_signed_zero = $opts{check_signed_zero} || 0;

    return (0, "dtype mismatch: $got->{dtype} != $exp->{dtype}")
        if $got->{dtype} ne $exp->{dtype};

    my $gs = join(',', @{$got->{shape}});
    my $es = join(',', @{$exp->{shape}});
    return (0, "shape mismatch: [$gs] != [$es]") if $gs ne $es;

    my $gv = $got->{values};
    my $ev = $exp->{values};
    return (0, "count mismatch: " . scalar(@$gv) . " != " . scalar(@$ev))
        if scalar(@$gv) != scalar(@$ev);

    my $is_float = ($exp->{dtype} eq 'f32' || $exp->{dtype} eq 'f64');
    my $tol = defined($opts{tol}) ? $opts{tol}
            : ($exp->{dtype} eq 'f32' ? 1e-5 : 1e-10);
    my $max_err = 0.0;

    for my $i (0 .. $#$ev) {
        my ($a, $b) = ($gv->[$i], $ev->[$i]);
        if (!$is_float) {
            return (0, "integer mismatch at $i: $a != $b") if $a != $b;
            next;
        }
        if (is_nan($a) || is_nan($b)) {
            if ($nan_eq && is_nan($a) && is_nan($b)) {
                next;
            }
            return (0, "NaN mismatch at $i: got=$a exp=$b");
        }
        if (is_inf($a) || is_inf($b)) {
            if ($a == $b) {
                next;
            }
            return (0, "Inf mismatch at $i: got=$a exp=$b");
        }
        if ($check_signed_zero && $a == 0 && $b == 0) {
            if (is_neg_zero($a) != is_neg_zero($b)) {
                return (0, "signed zero mismatch at $i");
            }
        }
        my $abs_err = abs($a - $b);
        my $bound   = $tol + $tol * abs($b);
        if ($abs_err > $bound) {
            return (0, sprintf("float mismatch at $i: got=%.17g exp=%.17g err=%.3e > %.3e",
                               $a, $b, $abs_err, $bound));
        }
        $max_err = $abs_err if $abs_err > $max_err;
    }
    return (1, $max_err);
}

sub parse_result_lines {
    my ($text) = @_;
    my %results;
    my $saw_pass = 0;
    for my $line (split /\r?\n/, $text) {
        $saw_pass = 1 if $line eq 'ODIN_TESTS_PASSED' || $line eq 'ODIN_NATIVE_PASSED';
        next unless $line =~ /^RESULT\s+/;
        my @parts = split /\s+/, $line;
        die "Malformed RESULT line: $line\n" if @parts < 5;
        my ($name, $dtype, $rank) = @parts[1, 2, 3];
        my @shape = @parts[4 .. 4 + $rank - 1];
        my $count = $parts[4 + $rank];
        my @vals  = @parts[5 + $rank .. $#parts];
        die "Count mismatch in $name\n" if @vals != $count;
        @vals = map { 0 + $_ } @vals;
        $results{$name} = {
            dtype  => $dtype,
            shape  => \@shape,
            values => \@vals,
        };
    }
    return ($saw_pass, \%results);
}

# 1. Comparator self-tests (CI07) ---------------------------------------------
subtest 'Perl comparator self-tests (CI07)' => sub {
    my $nan = 0+'nan';
    my $inf = 9**9**9;
    my $ninf = -(9**9**9);
    my $nz  = -0.0;
    my $pz  = +0.0;

    my ($ok, $msg);
    ($ok, $msg) = compare_observations(
        { dtype => 'f64', shape => [2], values => [1.0, 2.0] },
        { dtype => 'f64', shape => [2], values => [1.0, 2.0] },
    );
    ok($ok, 'finite exact match');

    ($ok, $msg) = compare_observations(
        { dtype => 'f64', shape => [1], values => [$inf] },
        { dtype => 'f64', shape => [1], values => [$inf] },
    );
    ok($ok, '+inf == +inf');

    ($ok, $msg) = compare_observations(
        { dtype => 'f64', shape => [1], values => [$ninf] },
        { dtype => 'f64', shape => [1], values => [$ninf] },
    );
    ok($ok, '-inf == -inf');

    ($ok, $msg) = compare_observations(
        { dtype => 'f64', shape => [1], values => [$inf] },
        { dtype => 'f64', shape => [1], values => [$ninf] },
    );
    ok(!$ok, '+inf != -inf rejected');

    ($ok, $msg) = compare_observations(
        { dtype => 'f64', shape => [1], values => [$nan] },
        { dtype => 'f64', shape => [1], values => [4.0] },
    );
    ok(!$ok, 'NaN vs finite rejected');

    ($ok, $msg) = compare_observations(
        { dtype => 'f64', shape => [1], values => [$nan] },
        { dtype => 'f64', shape => [1], values => [$nan] },
        nan_eq => 0,
    );
    ok(!$ok, 'NaN vs NaN rejected under strict policy');

    ($ok, $msg) = compare_observations(
        { dtype => 'f64', shape => [1], values => [$nan] },
        { dtype => 'f64', shape => [1], values => [$nan] },
        nan_eq => 1,
    );
    ok($ok, 'NaN vs NaN accepted under nan_eq policy');

    ($ok, $msg) = compare_observations(
        { dtype => 'f64', shape => [1], values => [$nz] },
        { dtype => 'f64', shape => [1], values => [$pz] },
        check_signed_zero => 1,
    );
    ok(!$ok, 'signed zero mismatch rejected when requested');

    ($ok, $msg) = compare_observations(
        { dtype => 'i64', shape => [1], values => [42] },
        { dtype => 'i64', shape => [1], values => [43] },
    );
    ok(!$ok, 'integer mismatch rejected');

    ($ok, $msg) = compare_observations(
        { dtype => 'f64', shape => [2, 1], values => [1.0, 2.0] },
        { dtype => 'f64', shape => [1, 2], values => [1.0, 2.0] },
    );
    ok(!$ok, 'shape mismatch rejected');

    ($ok, $msg) = compare_observations(
        { dtype => 'f32', shape => [1], values => [1.0] },
        { dtype => 'f64', shape => [1], values => [1.0] },
    );
    ok(!$ok, 'dtype mismatch rejected');

    # Deliberately defective RESULT observation rejection
    my ($saw, $bad) = parse_result_lines("RESULT expr f32 2 2 3 6 999 14 22 30 38 46\nODIN_TESTS_PASSED\n");
    ok($saw, 'parsed deliberate defective line');
    ($ok, $msg) = compare_observations(
        $bad->{expr},
        { dtype => 'f32', shape => [2, 3], values => [6, 14, 22, 30, 38, 46] },
    );
    ok(!$ok, 'deliberately defective RESULT observation rejected');
};

# 2. Fetch PyTorch oracle JSON once (Python is oracle-only) -------------------
my $oracle_json = `"$python" "$root/tests/python/emit_oracle.py" 2>/dev/null`;
die "Failed to run PyTorch oracle emit_oracle.py\n" if $? != 0;
my $oracle = decode_json($oracle_json);
my $oracle_cases = $oracle->{cases};

# 3. Build fault-injection library and ci_probe --------------------------------
my $oom_so = "$root/build/lib/liboom_inject.so";
system($cc, '-O2', '-fPIC', '-shared', "$root/tests/investigative/oom_inject.c", '-ldl', '-o', $oom_so) == 0
    or die "Failed to build liboom_inject.so\n";

my @backends_to_run;
if ($backend eq 'all') {
    @backends_to_run = ('c', 'multicore');
} elsif ($backend ne 'native') {
    @backends_to_run = ($backend);
}

for my $fb (@backends_to_run) {
    subtest "Futhark backend: $fb" => sub {
        local $ENV{FUTHARK_BACKEND} = $fb;
        my $build_out = `"$root/scripts/build.sh" 2>&1`;
        is($? >> 8, 0, "scripts/build.sh ($fb) succeeded") or diag($build_out);

        my $odin_out = `"$root/build/bin/odintorch_odin_tests" 2>&1`;
        is($? >> 8, 0, "odintorch_odin_tests ($fb) exited 0") or diag($odin_out);

        my ($saw_pass, $got_cases) = parse_result_lines($odin_out);
        ok($saw_pass, "ODIN_TESTS_PASSED marker present ($fb)");

        # Oracle comparisons owned by Perl
        for my $name (sort keys %$oracle_cases) {
            ok(exists $got_cases->{$name}, "RESULT $name emitted ($fb)");
            if (exists $got_cases->{$name}) {
                my ($ok, $info) = compare_observations($got_cases->{$name}, $oracle_cases->{$name});
                ok($ok, "oracle match $name ($fb)") or diag($info);
            }
        }

        # Independent analytical mathematics in Perl
        my @x_u = (0.25, 1.0, 2.25, 4.0);
        my @exp_unary = map {
            my $u = sqrt($_);
            log(exp(-$u) + sin($u) + 2.0) + cos($u);
        } @x_u;
        my ($ok_u, $info_u) = compare_observations(
            $got_cases->{unary_f64},
            { dtype => 'f64', shape => [4], values => \@exp_unary },
        );
        ok($ok_u, "analytical unary_f64 ($fb)") or diag($info_u);

        # Analytical ag_loss / ag_grad_x / ag_grad_y for sum((x*y + 1.5)^2)
        my @ax = (2.0, -3.0, 0.5);
        my @ay = (1.5, 4.0, -2.0);
        my ($aloss, @agx, @agy) = (0.0);
        for my $i (0 .. 2) {
            my $s = $ax[$i] * $ay[$i] + 1.5;
            $aloss += $s * $s;
            push @agx, 2.0 * $s * $ay[$i];
            push @agy, 2.0 * $s * $ax[$i];
        }
        my ($ok_al, $info_al) = compare_observations($got_cases->{ag_loss}, { dtype => 'f64', shape => [], values => [$aloss] });
        ok($ok_al, "analytical ag_loss ($fb)") or diag($info_al);
        my ($ok_gx, $info_gx) = compare_observations($got_cases->{ag_grad_x}, { dtype => 'f64', shape => [3], values => \@agx });
        ok($ok_gx, "analytical ag_grad_x ($fb)") or diag($info_gx);
        my ($ok_gy, $info_gy) = compare_observations($got_cases->{ag_grad_y}, { dtype => 'f64', shape => [3], values => \@agy });
        ok($ok_gy, "analytical ag_grad_y ($fb)") or diag($info_gy);

        # Metamorphic invariants
        my ($ok_m1, $im1) = compare_observations($got_cases->{futhark_vector_add}, $got_cases->{futhark_vector_add_tensor});
        ok($ok_m1, "metamorphic: vector_add == vector_add_tensor ($fb)") or diag($im1);
        my ($ok_m2, $im2) = compare_observations($got_cases->{futhark_saxpy}, $got_cases->{futhark_saxpy_tensor});
        ok($ok_m2, "metamorphic: saxpy == saxpy_tensor ($fb)") or diag($im2);
        my ($ok_m3, $im3) = compare_observations($got_cases->{futhark_row_sum}, $got_cases->{futhark_row_sum_tensor});
        ok($ok_m3, "metamorphic: row_sum == row_sum_tensor ($fb)") or diag($im3);
        my ($ok_m4, $im4) = compare_observations($got_cases->{futhark_matmul_2d}, $got_cases->{futhark_matmul_tensor});
        ok($ok_m4, "metamorphic: matmul_2d == matmul_tensor ($fb)") or diag($im4);

        my $sum_of_row_sums = $got_cases->{sum_dim}->{values}->[0] + $got_cases->{sum_dim}->{values}->[1];
        ok(abs($sum_of_row_sums - $got_cases->{sum_all}->{values}->[0]) < 1e-12,
           "metamorphic: sum(sum_dim) == sum_all ($fb)");

        # CTest & Contract suite
        my $ctest_out = `ctest --test-dir "$root/build/cmake" --output-on-failure 2>&1`;
        is($? >> 8, 0, "CTest 2/2 passed ($fb)") or diag($ctest_out);

        my $contract_out = `"$root/tests/contracts/run.sh" all 2>&1`;
        is($? >> 8, 0, "Contract suite 18/18 passed ($fb)") or diag($contract_out);

        # Controlled fault injection (CI02 subprocess containment)
        my $probe = "$root/build/bin/ci_probe";
        my $rpath = "-Wl,-rpath,$root/build/lib" . ($lt_lib ? " -Wl,-rpath,$lt_lib" : "");
        system("$odin build $root/tests/investigative -collection:odintorch=$root -out:$probe -extra-linker-flags:\"-L$root/build/lib $rpath\"") == 0
            or die "Failed to build ci_probe\n";

        my $ci02_ok = `$probe ci02 2>&1`;
        chomp $ci02_ok;
        is($ci02_ok, "ISOLATED_OK=9,9,9,9", "CI02 isolated Futhark normal execution ($fb)");

        my $ci02_oom = `LD_PRELOAD=$oom_so OT_INJECT_OOM=1 $probe ci02 2>&1`;
        my $ci02_oom_rc = $? >> 8;
        chomp $ci02_oom;
        ok($ci02_oom_rc == 0 && $ci02_oom =~ /^ISOLATED_ERR=Futhark: isolated worker/m,
           "CI02 OOM fault-injection contained into recoverable error ($fb)");

        my $ci_out = `perl "$root/tests/investigate_ci.pl" 2>&1`;
        is($? >> 8, 0, "CI01/CI03/CI04/CI05/CI07 investigative suite passed ($fb)") or diag($ci_out);
    };
}

my $native_results;
if ($backend eq 'all' || $backend eq 'native') {
    subtest 'Native Odin CPU provider (no LibTorch, no Futhark)' => sub {
        my $native_bin = "$root/build/bin/odintorch_native_tests";
        my $build_out = `"$odin" build "$root/tests/native" -collection:odintorch="$root" -out:"$native_bin" 2>&1`;
        is($? >> 8, 0, 'pure Odin native binary built without LibTorch or Futhark') or diag($build_out);

        my $native_out = `"$native_bin" 2>&1`;
        is($? >> 8, 0, 'odintorch_native_tests exited 0') or diag($native_out);

        my ($saw_pass, $got_native) = parse_result_lines($native_out);
        ok($saw_pass, 'ODIN_NATIVE_PASSED marker present');
        $native_results = $got_native;

        for my $name (sort keys %$got_native) {
            if (exists $oracle_cases->{$name}) {
                my ($ok, $info) = compare_observations($got_native->{$name}, $oracle_cases->{$name});
                ok($ok, "native vs oracle: $name") or diag($info);
            }
        }
    };
}

if ($backend eq 'all' && $native_results) {
    subtest 'Differential provider equivalence (Native Odin vs LibTorch)' => sub {
        my $odin_out = `"$root/build/bin/odintorch_odin_tests" 2>&1`;
        my (undef, $got_lt) = parse_result_lines($odin_out);
        for my $name (sort keys %$native_results) {
            next unless exists $got_lt->{$name};
            my ($ok, $info) = compare_observations($native_results->{$name}, $got_lt->{$name});
            ok($ok, "differential equivalence: $name") or diag($info);
        }
    };
}

done_testing();
