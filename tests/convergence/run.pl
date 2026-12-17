#!/usr/bin/env perl
use strict;
use warnings;
use Test::More;
use Cwd qw(abs_path);
use File::Basename qw(dirname);
use lib abs_path(dirname(dirname(__FILE__))) . '/verification';
use Observations qw(parse_result_lines parse_obs_lines verify_inventory);

my $root = abs_path(dirname(dirname(dirname(__FILE__))));
chdir $root or die "chdir $root: $!";
my $odin = $ENV{ODIN} || 'odin';
my $cc = $ENV{CC} || 'cc';
my $lib = "$root/build/lib";
my $lt = $ENV{LIBTORCH_ROOT} ? "$ENV{LIBTORCH_ROOT}/lib" : '';
my $rpath = "-Wl,-rpath,$lib" . ($lt ? " -Wl,-rpath,$lt" : '');

sub build_probe {
    my ($name, $dir) = @_;
    my $out = "$root/build/bin/$name";
    my $cmd = "$odin build $dir -collection:odintorch=$root -out:$out -extra-linker-flags:\"-L$lib $rpath\" 2>&1";
    my $log = `$cmd`;
    return ($? >> 8, $out, $log);
}

sub check_inventory_and_value {
    my ($text, $expected, $label) = @_;
    my $parsed = parse_obs_lines($text);
    my @names = sort keys %$expected;
    my ($ok, $why) = verify_inventory($parsed, \@names, $label);
    ok($ok, "$label observation inventory exact") or diag($why);
    for my $name (@names) {
        next unless exists $parsed->{results}{$name};
        my $got = join(" ", @{$parsed->{results}{$name}});
        my $exp = $expected->{$name};
        if (defined $exp) {
            is($got, $exp, "$label $name value");
        }
    }
}

sub run_probe {
    my ($exe, $mode, $preload) = @_;
    my $prefix = defined($preload) ? "LD_PRELOAD=$preload " : '';
    my $out = `${prefix}$exe $mode 2>&1`;
    return ($? >> 8, $out);
}

subtest 'Requirement 1: Odin-owned differentiation across providers' => sub {
    my ($rc, $exe, $log) = build_probe('convergence_probe', "$root/tests/convergence/probe");
    is($rc, 0, 'convergence probe builds') or diag($log);
    return if $rc != 0;

    my $shim = "$root/build/lib/libforbid_abi.so";
    system($cc, '-shared', '-fPIC', "$root/tests/convergence/forbid_abi.c", '-o', $shim) == 0
        or die "failed to build forbid shim\n";

    my ($orc, $out) = run_probe($exe, 'libtorch_unified', $shim);
    is($orc, 0, 'LibTorch public autograd runs without LibTorch autograd or metadata ABI calls') or diag($out);
    ok($out !~ /FORBIDDEN_ABI_CALL/, 'no forbidden ABI calls observed');
    ok($out =~ /PROBE_OK/, 'probe completed');

    my %expected = (
        loss                => sprintf("%.17g", 30.7225),
        gx0                 => sprintf("%.17g", 15.6),
        gx1                 => sprintf("%.17g", -36),
        gx2                 => sprintf("%.17g", -1.5),
        gy0                 => sprintf("%.17g", 10.5),
        gy1                 => sprintf("%.17g", -18),
        gy2                 => sprintf("%.17g", -0.75),
        explicit_seed_grad  => sprintf("%.17g", 24),
        zero_grad_value     => sprintf("%.17g", 0),
        has_grad_after_clear => '1',
        retry_grad          => sprintf("%.17g", 24),
        retain_nonleaf0     => sprintf("%.17g", 4),
        retain_nonleaf1     => sprintf("%.17g", -6),
        exp_d1              => sprintf("%.17g", exp(3)),
        exp_d2              => sprintf("%.17g", exp(3)),
    );
    check_inventory_and_value($out, \%expected, 'libtorch_unified');

    # The expected values above are computed analytically, but the probe emits
    # slightly different decimal formatting for floating arithmetic.
    my $ok_val = sub {
        my ($name, $want) = @_;
        my $parsed = parse_obs_lines($out);
        my $got = $parsed->{results}{$name};
        return 0 unless $got;
        return abs($got->[0] - $want) <= 1e-10 * (1 + abs($want));
    };
    for my $pair (['loss', 30.7225], ['gx0', 15.6], ['gx1', -36], ['gx2', -1.5],
                  ['gy0', 10.5], ['gy1', -18], ['gy2', -0.75],
                  ['explicit_seed_grad', 24], ['retry_grad', 24],
                  ['retain_nonleaf0', 4], ['retain_nonleaf1', -6],
                  ['exp_d1', exp(3)], ['exp_d2', exp(3)], ['zero_grad_value', 0]) {
        ok($ok_val->($pair->[0], $pair->[1]), "analytical libtorch value $pair->[0]");
    }

    my ($frc, $fout) = run_probe($exe, 'libtorch_futhark_grad', $shim);
    is($frc, 0, 'LibTorch-backed Futhark differentiable op works') or diag($fout);
    ok($fout !~ /FORBIDDEN_ABI_CALL/, 'contact with LibTorch autograd absent for Futhark path');
    my $fp = parse_obs_lines($fout);
    is(join(" ", @{$fp->{results}{forward} || []}), '18', 'futhark forward 18');
    is(join(" ", @{$fp->{results}{grad} || []}), '12', 'futhark backward 12');
};

subtest 'Requirement 2: Native-provider public API parity' => sub {
    my ($rc, $exe, $log) = build_probe('convergence_probe', "$root/tests/convergence/probe");
    is($rc, 0, 'convergence probe builds') or diag($log);
    return if $rc != 0;
    my $shim = "$root/build/lib/libforbid_abi.so";
    system($cc, '-shared', '-fPIC', "$root/tests/convergence/forbid_abi.c", '-o', $shim) == 0
        or die "failed to build forbid shim\n";
    my ($orc, $out) = run_probe($exe, 'native_parity', $shim);
    is($orc, 0, 'native provider covers the full public API') or diag($out);
    ok($out !~ /FORBIDDEN_ABI_CALL/, 'native public API makes no LibTorch policy ABI calls');
    my $p = parse_obs_lines($out);
    my %exp = (
        eye_sum => '3', arange_len => '3', arange_last => '4',
        from_i64_sum => '10', from_i32_last => '-20',
        reshape_shape0 => '3', transpose_contiguous => '1',
        slice_value => '4', index_select_value => '3', contiguous_value => '4',
        sum_dim => '6', mean_dim => '2.5', min_all => '1', max_all => '6',
        argmax => '2', neg => '-3',
        vjp_nonleaf0 => '1', vjp_nonleaf1 => '3',
        vjp_leaf0 => '4', vjp_leaf1 => '-6', zeroed => '0', cleared => '1',
        cube_d1 => '27', cube_d2 => '18', try_rocm_rejected => '1', try_copy_first => '1',
    );
    my @names = sort keys %exp;
    my ($ok, $why) = verify_inventory($p, \@names, 'native_parity');
    ok($ok, 'native parity observation inventory exact') or diag($why);
    for my $n (@names) {
        my $got = join(" ", @{$p->{results}{$n} || []});
        if ($got eq $exp{$n} || (abs($got - $exp{$n}) <= 1e-10 * (1 + abs($exp{$n})))) {
            pass("native parity $n = $exp{$n}");
        } else {
            fail("native parity $n: got $got expected $exp{$n}");
        }
    }
};

subtest 'Requirement 3: Odin-owned semantic validation and metadata' => sub {
    my ($rc, $exe, $log) = build_probe('convergence_probe', "$root/tests/convergence/probe");
    is($rc, 0, 'convergence probe builds') or diag($log);
    return if $rc != 0;
    my $shim = "$root/build/lib/libforbid_abi.so";
    my ($orc, $out) = run_probe($exe, 'semantics', $shim);
    is($orc, 0, 'semantic probe runs without backend metadata queries') or diag($out);
    ok($out !~ /FORBIDDEN_ABI_CALL/, 'no retrospective backend metadata calls');
    my $p = parse_obs_lines($out);
    my %exp = (
        broadcast_error => '1', reshape_error => '1', matmul_error => '1',
        axis_error => '1', device_error => '1',
        transpose_contig => '0', contiguous_contig => '1',
        transpose_rank => '2', transpose_dim0 => '3', transpose_dim1 => '2',
        broadcast_value => '16',
    );
    my @names = sort keys %exp;
    my ($ok, $why) = verify_inventory($p, \@names, 'semantics');
    ok($ok, 'semantics observation inventory exact') or diag($why);
    for my $n (@names) {
        my $got = join(" ", @{$p->{results}{$n} || []});
        is($got, $exp{$n}, "semantics $n");
    }
};

subtest 'Requirement 4: Futhark containment on all supported paths' => sub {
    my ($rc, $exe, $log) = build_probe('convergence_oom_probe', "$root/tests/convergence/oom_probe");
    is($rc, 0, 'oom probe builds') or diag($log);
    return if $rc != 0;
    my $oom = "$root/build/lib/liboom_inject.so";
    system($cc, '-O2', '-fPIC', '-shared', "$root/tests/investigative/oom_inject.c", '-ldl', '-o', $oom) == 0
        or die "failed to build liboom_inject.so\n";
    my %normal = (
        vector_add        => [9, 9, 9, 9],
        saxpy             => [10.5, 12, 13.5, 15],
        row_sum           => [6, 15],
        matmul            => [1, 3, 5, 9, 4, 10],
        vector_add_tensor => [9, 9, 9, 9],
        saxpy_tensor      => [10.5, 12, 13.5, 15],
        row_sum_tensor    => [6, 15],
        matmul_tensor     => [1, 3, 5, 9, 4, 10],
    );
    for my $mode (sort keys %normal) {
        my ($nrc, $nout) = run_probe($exe, $mode);
        is($nrc, 0, "normal $mode succeeds") or diag($nout);
        my $p = parse_obs_lines($nout);
        my @got = map { 0 + $_ } @{$p->{results}{result} || []};
        my @want = @{$normal{$mode}};
        is(scalar(@got), scalar(@want), "normal $mode result count") and
        ok(!grep { abs($got[$_] - $want[$_]) > 1e-5 } 0 .. $#want, "normal $mode values");

        my ($orc, $oout) = run_probe($exe, $mode, $oom);
        # oom injection activates only in the isolated worker child.
        is($orc, 0, "OOM $mode is contained into a recoverable result") or diag($oout);
        like($oout, qr/^CONTAINED_ERR=Futhark: isolated worker/m, "OOM $mode reports contained error") or diag($oout);
    }
};

subtest 'Requirement 5: Verification observation inventory integrity' => sub {
    my $dup = "RESULT a f64 1 1 1 1\nRESULT a f64 1 1 1 2\n";
    my $p = parse_result_lines($dup);
    is_deeply($p->{duplicates}, ['a'], 'duplicate RESULT observations are detected');
    my ($ok, $why) = verify_inventory($p, ['a'], 'dup');
    ok(!$ok && $why =~ /duplicate/a, 'duplicate observation fails inventory check');

    my $missing = parse_result_lines("RESULT a f64 1 1 1 1\n");
    ($ok, $why) = verify_inventory($missing, ['a', 'b'], 'missing');
    ok(!$ok && $why =~ /missing: b/, 'missing observation fails inventory check');

    my $extra = parse_result_lines("RESULT a f64 1 1 1 1\nRESULT b f64 1 1 1 2\n");
    ($ok, $why) = verify_inventory($extra, ['a'], 'extra');
    ok(!$ok && $why =~ /unexpected: b/, 'unexpected observation fails inventory check');

    my $exact = parse_result_lines("RESULT a f64 1 1 1 1\n");
    ($ok, $why) = verify_inventory($exact, ['a'], 'exact');
    ok($ok, 'exact inventory passes');
};

subtest 'Requirement 6: Coherent provider execution interface' => sub {
    my ($rc, $exe, $log) = build_probe('convergence_provider_probe', "$root/tests/convergence/provider_probe");
    is($rc, 0, 'provider interface probe builds') or diag($log);
    return if $rc != 0;
    my ($orc, $out) = run_probe($exe, '');
    is($orc, 0, 'provider interface probe runs') or diag($out);
    my $p = parse_obs_lines($out);
    my %exp = (
        lt_kind => '1', nat_kind => '0', lt_grad => '1', nat_grad => '1',
        lt_f64 => '1', nat_f64 => '1',
        futhark_f32 => '1', futhark_isolated => '1', futhark_matmul => '1',
        lt_sum => '10', nat_sum => '10',
    );
    my @names = sort keys %exp;
    my ($ok, $why) = verify_inventory($p, \@names, 'provider_interface');
    ok($ok, 'provider interface observation inventory exact') or diag($why);
    for my $n (@names) {
        is(join(" ", @{$p->{results}{$n} || []}), $exp{$n}, "provider interface $n");
    }
};

subtest 'Requirement 7: Documentation reconciled with implementation' => sub {
    my %docs;
    for my $name (qw(README.md ARCHITECTURE.md DECISIONS.md ROADMAP.md AGENTS.md DEVELOPMENT_LOG.md)) {
        open my $fh, '<', "$root/$name" or do { fail("read $name"); next; };
        local $/;
        $docs{$name} = <$fh>;
        close $fh;
    }
    unlike($docs{'README.md'}, qr/\(plus LibTorch provider autograd\)/, 'README has no stale LibTorch autograd claim');
    unlike($docs{'ROADMAP.md'}, qr/Completed architectural convergence/, 'ROADMAP does not claim premature completion');
    like($docs{'ARCHITECTURE.md'}, qr/Odin-owned differentiation/i, 'ARCHITECTURE describes Odin-owned differentiation');
    like($docs{'ARCHITECTURE.md'}, qr/containment/i, 'ARCHITECTURE describes containment across all Futhark paths');
    like($docs{'README.md'}, qr/all supported Futhark|every Futhark|all Futhark/i, 'README describes full Futhark containment');
};

done_testing();
