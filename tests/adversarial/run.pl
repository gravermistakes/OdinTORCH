#!/usr/bin/env perl
use strict;
use warnings;
use Test::More;
use Cwd qw(abs_path);
use File::Basename qw(dirname);
use lib abs_path(dirname(dirname(__FILE__))) . '/verification';
use Observations qw(parse_result_lines parse_obs_lines verify_inventory);
use Observations ();

my $root = abs_path(dirname(dirname(dirname(__FILE__))));
chdir $root or die "chdir $root: $!";
my $odin = $ENV{ODIN} || 'odin';
my $cc = $ENV{CC} || 'cc';
my $lib = "$root/build/lib";
my $lt = $ENV{LIBTORCH_ROOT} ? "$ENV{LIBTORCH_ROOT}/lib" : '';
my $rpath = "-Wl,-rpath,$lib" . ($lt ? " -Wl,-rpath,$lt" : '');

sub build_probe {
    my ($name, $dir, $extra) = @_;
    my $out = "$root/build/bin/$name";
    $extra = "-L$lib $rpath" unless defined $extra;
    my $flags = length($extra) ? " -extra-linker-flags:\"$extra\"" : '';
    my $cmd = "$odin build $dir -collection:odintorch=$root -out:$out$flags 2>&1";
    my $log = `$cmd`;
    return ($? >> 8, $out, $log);
}

sub check_obs {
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
            is($got, $exp, "$label $name exact");
        }
    }
}

subtest 'OT-001 native integer execution is dtype-specific and exact' => sub {
    my ($rc, $exe, $log) = build_probe('adversarial_integer_probe', "$root/tests/adversarial/integer_probe");
    is($rc, 0, 'integer probe builds') or diag($log);
    return if $rc != 0;
    my $out = `$exe 2>&1`;
    my $run_rc = $? >> 8;
    is($run_rc, 0, 'integer probe runs') or diag($out);
    my %exp;
    for my $p (qw(nat lt)) {
        $exp{"${p}_add_big"} = '9007199254740994';
        $exp{"${p}_sub_big"} = '9007199254740992';
        $exp{"${p}_mul_big"} = '9000000000000000';
        $exp{"${p}_add_overflow"} = '-9223372036854775808';
        $exp{"${p}_sub_overflow"} = '9223372036854775807';
        $exp{"${p}_mul_overflow"} = '0';
        $exp{"${p}_add_i32_overflow"} = '-2147483648';
        $exp{"${p}_mul_i32_overflow"} = '0';
        $exp{"${p}_mixed_add"} = '9007199254740994';
        $exp{"${p}_neg_big"} = '-9007199254740993';
        $exp{"${p}_neg_i64_min"} = '-9223372036854775808';
        $exp{"${p}_abs_i64_min"} = '-9223372036854775808';
        $exp{"${p}_sum_big"} = '9007199254740993';
        $exp{"${p}_sum_overflow"} = '-9223372036854775808';
        $exp{"${p}_sum_dim_big_0"} = '9007199254740994';
        $exp{"${p}_sum_dim_big_1"} = '0';
        $exp{"${p}_sum_dim_i32"} = '2147483648';
        $exp{"${p}_min_big"} = '-9007199254740993';
        $exp{"${p}_max_big"} = '9007199254740993';
        $exp{"${p}_argmax_big"} = '1';
        $exp{"${p}_index_select_big_0"} = '9007199254740995';
        $exp{"${p}_index_select_big_1"} = '9007199254740993';
        $exp{"${p}_matmul_big"} = '9007199254740994';
        $exp{"${p}_matmul_overflow"} = '-9223372036854775808';
        $exp{"${p}_matmul_i32"} = '-2147483648';
    }
    check_obs($out, \%exp, 'integer_exact');
    like($out, qr/INTEGER_PROBE_OK/, 'integer probe completed');
};

subtest 'OT-002 registry owns stable entries during growth and releases memory' => sub {
    my ($rc, $exe, $log) = build_probe('adversarial_registry_probe', "$root/tests/adversarial/registry_probe", '');
    is($rc, 0, 'registry probe builds against stable registry API') or diag($log);
    return if $rc != 0;
    my $out = `$exe 2>&1`;
    is($? >> 8, 0, 'registry probe runs') or diag($out);
    my $p = parse_obs_lines($out);
    my @names = qw(ptr_stable tensor_chunks storage_chunks tensor_capacity storage_capacity
                   tensor_live storage_live tensor_alloc_bytes storage_alloc_bytes
                   chunks_released bad_frees memory_returned live_cleanup_released
                   post_cleanup_memory reinit_index_reused stale_tensor_invalid
                   stale_storage_invalid);
    my ($ok, $why) = verify_inventory($p, \@names, 'registry');
    ok($ok, 'registry observation inventory exact') or diag($why);
    is(join(" ", @{$p->{results}{ptr_stable} || []}), '1', 'entry pointers stable across grow');
    ok(($p->{results}{tensor_chunks}[0] // 0) >= 34, 'tensor chunk count grows');
    ok(($p->{results}{storage_chunks}[0] // 0) >= 61, 'storage chunk count grows');
    ok(($p->{results}{tensor_capacity}[0] // 0) >= 121, 'tensor capacity grows');
    ok(($p->{results}{storage_capacity}[0] // 0) >= 121, 'storage capacity grows');
    is(join(" ", @{$p->{results}{bad_frees} || []}), '0', 'no bad frees');
    is(join(" ", @{$p->{results}{memory_returned} || []}), '1', 'tracked native memory returned');
    is(join(" ", @{$p->{results}{live_cleanup_released} || []}), '1', 'shutdown releases remaining live graph resources');
    is(join(" ", @{$p->{results}{post_cleanup_memory} || []}), '1', 'live graph memory returned on shutdown');
    is(join(" ", @{$p->{results}{reinit_index_reused} || []}), '1', 'shutdown allows reinitialization and index reuse');
    is(join(" ", @{$p->{results}{stale_tensor_invalid} || []}), '1', 'stale tensor handle rejected after shutdown/reinit');
    is(join(" ", @{$p->{results}{stale_storage_invalid} || []}), '1', 'stale storage handle rejected after shutdown/reinit');
    like($out, qr/REGISTRY_PROBE_OK/, 'registry probe completed');
};

subtest 'OT-003 provider output is independently validated against Odin expectations' => sub {
    my ($rc, $exe, $log) = build_probe('adversarial_provider_validation_probe', "$root/tests/adversarial/provider_validation_probe");
    is($rc, 0, 'provider validation probe builds') or diag($log);
    return if $rc != 0;
    my $out = `$exe 2>&1`;
    is($? >> 8, 0, 'provider validation probe runs') or diag($out);
    my %exp = (
        actual_mismatch_rejected => '1',
        actual_mismatch_kind     => '1',
        layout_ops_ok            => '1',
    );
    check_obs($out, \%exp, 'provider_validation');
    like($out, qr/PROVIDER_VALIDATION_PROBE_OK/, 'provider validation probe completed');
};

subtest 'OT-004 Futhark containment has bounded deadlines and deterministic cleanup' => sub {
    my ($rc, $exe, $log) = build_probe('adversarial_containment_probe', "$root/tests/adversarial/containment_probe");
    is($rc, 0, 'containment probe builds') or diag($log);
    return if $rc != 0;

    my $normal_out = `$exe normal 2>&1`;
    is($? >> 8, 0, 'normal independent worker execution succeeds') or diag($normal_out);
    like($normal_out, qr/CONTAINMENT_NORMAL_OK/, 'normal containment marker');

    my $hang = "$root/build/lib/libhang_worker.so";
    system($cc, '-O2', '-fPIC', '-shared', "$root/tests/adversarial/hang_worker.c", '-ldl', '-o', $hang) == 0
        or die "failed to build libhang_worker.so\n";

    my $timeout_out = `timeout 5s env OT_HANG_WORKER=1 OT_FUTHARK_TIMEOUT_MS=250 LD_PRELOAD=$hang $exe timeout 2>&1`;
    my $timeout_rc = $? >> 8;
    is($timeout_rc, 0, 'hung worker is contained before deadline') or diag($timeout_out);
    like($timeout_out, qr/^CONTAINED_ERR=Futhark: isolated worker.*timed out/am, 'timeout returns contained error') or diag($timeout_out);
    my ($elapsed) = $timeout_out =~ /^ELAPSED_MS=([0-9.]+)/m;
    ok(defined $elapsed && $elapsed < 5000, 'timeout deadline is bounded') or diag($timeout_out);

    my $cleanup_out = `timeout 5s env OT_HANG_WORKER=1 OT_FUTHARK_TIMEOUT_MS=150 LD_PRELOAD=$hang $exe cleanup 2>&1`;
    is($? >> 8, 0, 'repeated timeouts complete deterministically') or diag($cleanup_out);
    like($cleanup_out, qr/^CONTAINED_COUNT=3$/m, 'every repeated timeout contained and reaped') or diag($cleanup_out);

    my $mt_out = `timeout 20s $exe multithreaded 2>&1`;
    is($? >> 8, 0, 'Futhark kernels run without fork deadlock while other threads allocate') or diag($mt_out);
    like($mt_out, qr/^MULTITHREAD_OK=12$/m, 'multithreaded calls completed') or diag($mt_out);

    my $src;
    {
        open my $fh, '<', "$root/futhark/futhark.odin" or die "open futhark.odin: $!";
        local $/;
        $src = <$fh>;
        close $fh;
    }
    unlike($src, qr/\bposix\.fork\b/, 'Futhark containment does not call fork in-process');
};

subtest 'OT-005 observation numeric tokens are lexically validated and exact' => sub {
    my $warnings = '';
    local $SIG{__WARN__} = sub { $warnings .= $_[0] };
    my $bad_float = parse_result_lines("RESULT bad f64 1 2 1 1junk\n");
    ok(@{$bad_float->{malformed}} > 0, 'malformed f64 token rejected before numeric conversion');
    ok(!exists $bad_float->{results}{bad}, 'malformed f64 observation not admitted');
    is($warnings, '', 'malformed token does not trigger numeric coercion warning');

    for my $case (
        ['RESULT bad i64 1 2 1 1.5', 'float token rejected for i64'],
        ['RESULT bad i64 1 2 1 1e3', 'exponent token rejected for i64'],
        ['RESULT bad i64 1 2 1 12abc', 'suffix token rejected for i64'],
        ['RESULT bad f64 1 2 1 12.5x', 'suffix token rejected for f64'],
        ['RESULT bad i32 1 1 1 999999999999', 'out-of-range i32 token rejected'],
        ['RESULT bad i64 1 1 1 9223372036854775808', 'out-of-range i64 token rejected'],
    ) {
        my $p = parse_result_lines("$case->[0]\n");
        ok(@{$p->{malformed}} > 0, $case->[1]) or diag("malformed: @{$p->{malformed}}");
        ok(!exists $p->{results}{bad}, "$case->[1] (not admitted)");
    }

    my $good = parse_result_lines("RESULT ok i64 1 1 1 9007199254740993\nRESULT f f64 1 1 1 nan\n");
    ok(!@{$good->{malformed}}, 'valid integer and special float tokens accepted')
        or diag("@{$good->{malformed}}");
    is($good->{results}{ok}{values}[0], '9007199254740993', 'exact i64 token preserved as decimal string');
    ok($good->{results}{f}{values}[0] != $good->{results}{f}{values}[0], 'nan token parsed as NaN');

    my $bad_obs = parse_obs_lines("OBS x 1bad\nOBS y 12.5\n");
    ok(@{$bad_obs->{malformed}} > 0, 'malformed OBS numeric token rejected');

    my $cmp = Observations->can('compare_observations');
    ok($cmp, 'Observations module owns exact comparator') or return;
    my ($ok, $msg) = $cmp->(
        { dtype => 'i64', shape => [1], values => ['9007199254740993'] },
        { dtype => 'i64', shape => [1], values => [9007199254740992] },
    );
    ok(!$ok, 'exact integer comparison distinguishes 2^53+1 from 2^53') or diag($msg);
    ($ok, $msg) = $cmp->(
        { dtype => 'i64', shape => [1], values => ['9007199254740993'] },
        { dtype => 'i64', shape => [1], values => ['9007199254740993'] },
    );
    ok($ok, 'exact integer comparison accepts identical large i64') or diag($msg);
    ($ok, $msg) = $cmp->(
        { dtype => 'i64', shape => [1], values => ['-9223372036854775808'] },
        { dtype => 'i64', shape => [1], values => ['-9223372036854775808'] },
    );
    ok($ok, 'exact integer comparison accepts i64 minimum') or diag($msg);
};

subtest 'Futhark provider integration separates storage from kernel capabilities' => sub {
    my ($rc, $exe, $log) = build_probe('adversarial_capability_probe', "$root/tests/adversarial/capability_probe");
    is($rc, 0, 'capability probe builds against separated storage/kernel contracts') or diag($log);
    return if $rc != 0;
    my $out = `$exe 2>&1`;
    is($? >> 8, 0, 'capability probe runs') or diag($out);
    my %exp = (
        lt_storage_f64           => '1',
        lt_storage_copy          => '1',
        nat_storage_i64          => '1',
        nat_storage_mutate       => '1',
        lt_kernel_matmul         => '1',
        lt_kernel_grad           => '1',
        nat_kernel_reductions    => '1',
        nat_kernel_grad          => '1',
        futhark_kernel_registered => '1',
        futhark_storage_registered => '0',
        futhark_f32              => '1',
        futhark_f64              => '0',
        futhark_failure_isolated => '1',
        futhark_matmul           => '1',
        futhark_vector_add       => '1',
        futhark_row_sum          => '1',
    );
    check_obs($out, \%exp, 'capabilities');
    like($out, qr/CAPABILITY_PROBE_OK/, 'capability probe completed');
};

subtest 'Kernel-provider dispatch and minimal independent provider' => sub {
    my ($rc, $exe, $log) = build_probe('adversarial_kernel_provider_probe', "$root/tests/adversarial/kernel_provider_probe");
    is($rc, 0, 'kernel provider probe builds against dispatch contract') or diag($log);
    return if $rc != 0;
    my $out = `$exe 2>&1`;
    is($? >> 8, 0, 'kernel provider probe runs') or diag($out);
    my %exp = (
        minimal_registered => '1', minimal_execute_present => '1',
        minimal_f32 => '1', minimal_vector_add => '1',
        futhark_execute_present => '1',
        direct_out0 => '11', direct_out3 => '44', minimal_selected => '1',
        futhark_direct_out0 => '11', futhark_direct_out3 => '44', futhark_selected => '1',
        nat_out0 => '5', nat_out1 => '7', nat_out2 => '9',
        nat_grad_attached => '1', nat_grad_a_sum => '3', nat_grad_b_sum => '3',
        lt_out0 => '5', lt_out1 => '7', lt_out2 => '9',
        lt_grad_attached => '1', lt_grad_a_sum => '3', lt_grad_b_sum => '3',
        bad_output_rejected => '1', bad_output_kind => '1',
        missing_provider_rejected => '1',
    );
    check_obs($out, \%exp, 'kernel_provider');
    like($out, qr/KERNEL_PROVIDER_PROBE_OK/, 'kernel provider probe completed');
};

subtest 'Explicit integer scalar promotion precision and provider parity' => sub {
    my ($rc, $exe, $log) = build_probe('adversarial_scalar_promotion_probe', "$root/tests/adversarial/scalar_promotion_probe");
    is($rc, 0, 'scalar promotion probe builds against explicit integer scalar API') or diag($log);
    return if $rc != 0;
    my $out = `$exe 2>&1`;
    is($? >> 8, 0, 'scalar promotion probe runs') or diag($out);
    my %exp;
    for my $p (qw(nat lt)) {
        $exp{"${p}_add_i64_big"} = '18014398509481986';
        $exp{"${p}_add_i64_dtype"} = '2';
        $exp{"${p}_sub_i64_big"} = '0';
        $exp{"${p}_mul_i64_big"} = '18014398509481985';
        $exp{"${p}_add_i64_overflow"} = '-9223372036854775808';
        $exp{"${p}_sub_i64_underflow"} = '9223372036854775807';
        $exp{"${p}_add_i32_overflow"} = '-2147483648';
        $exp{"${p}_add_i32_dtype"} = '3';
        $exp{"${p}_add_i32_scalar_wrap"} = '1';
        $exp{"${p}_mul_i32_scalar_wrap"} = '0';
        $exp{"${p}_add_f32_scalar_round"} = '16777216';
        $exp{"${p}_add_f64_scalar_round"} = '9007199254740992';
        $exp{"${p}_float_scalar_dtype"} = '0';
        $exp{"${p}_float_scalar_value"} = '1.5';
        $exp{"${p}_scalar_grad_sum"} = '2';
    }
    check_obs($out, \%exp, 'scalar_promotion');
    like($out, qr/SCALAR_PROMOTION_PROBE_OK/, 'scalar promotion probe completed');
};

subtest 'Futhark worker transmission failure survival and descriptor isolation' => sub {
    my ($rc, $exe, $log) = build_probe('adversarial_containment_probe', "$root/tests/adversarial/containment_probe");
    is($rc, 0, 'containment probe builds for transmission/isolation checks') or diag($log);
    return if $rc != 0;

    my $die_worker = "$root/build/bin/adversarial_die_worker";
    system($cc, '-O2', "$root/tests/adversarial/die_worker.c", '-o', $die_worker) == 0
        or die "failed to build adversarial_die_worker\n";
    my $fd_worker = "$root/build/bin/adversarial_fd_probe_worker";
    system($cc, '-O2', "$root/tests/adversarial/fd_probe_worker.c", '-o', $fd_worker) == 0
        or die "failed to build adversarial_fd_probe_worker\n";

    my $sig_out = `$exe sigpipe_check 2>&1`;
    is($? >> 8, 0, 'SIGPIPE disposition check runs') or diag($sig_out);
    like($sig_out, qr/^SIGPIPE_HANDLED=1$/m, 'Futhark execution establishes SIGPIPE handling') or diag($sig_out);

    my $die_out = `timeout 10s env ODINTORCH_FUTHARK_WORKER=$die_worker OT_FUTHARK_TIMEOUT_MS=10000 $exe die_transmit 2>&1`;
    my $die_rc = $? >> 8;
    is($die_rc, 0, 'parent survives worker termination during request transmission') or diag($die_out);
    like($die_out, qr/^CONTAINED_ERR=Futhark: isolated worker/m, 'transmission failure is contained') or diag($die_out);
    like($die_out, qr/^PARENT_ALIVE=1/m, 'parent remains alive after SIGPIPE/EPIPE') or diag($die_out);

    my $fd_log = "$root/build/adversarial_fd_inherit.log";
    unlink $fd_log;
    my $fd_out = `timeout 10s env ODINTORCH_FUTHARK_WORKER=$fd_worker OT_WORKER_FD_LOG=$fd_log OT_FUTHARK_TIMEOUT_MS=10000 $exe concurrent_inherit 2>&1`;
    is($? >> 8, 0, 'concurrent worker spawns complete') or diag($fd_out);
    like($fd_out, qr/^CONCURRENT_CALLS_DONE=2$/m, 'both concurrent kernel calls returned') or diag($fd_out);
    open my $lfh, '<', $fd_log or do { fail('descriptor log exists'); diag("open $fd_log: $!"); return; };
    my @lines = <$lfh>;
    close $lfh;
    is(scalar(@lines), 2, 'both probe workers logged descriptor state');
    for my $i (0 .. $#lines) {
        like($lines[$i], qr/^extra_fds=0 extra_pipes=0$/m, "probe worker ".($i+1)." inherits no peer worker descriptors")
            or diag($lines[$i]);
    }
};

done_testing();
