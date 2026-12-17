#!/usr/bin/env perl
use strict;
use warnings;
use Test::More;
use Cwd qw(abs_path);
use File::Basename qw(dirname);

my $root = abs_path(dirname(dirname(__FILE__)));
chdir $root or die "chdir $root: $!";

my $odin = $ENV{ODIN} || 'odin';
my $lib  = "$root/build/lib";
my $lt   = $ENV{LIBTORCH_ROOT} ? "$ENV{LIBTORCH_ROOT}/lib" : '';
my $probe = "$root/build/bin/ci_probe";

if (!-x $probe || (stat("$root/tests/investigative/ci_probe.odin"))[9] > (stat($probe))[9]) {
    my $rpath = "-Wl,-rpath,$lib" . ($lt ? " -Wl,-rpath,$lt" : "");
    my $cmd = "$odin build $root/tests/investigative -collection:odintorch=$root -out:$probe -extra-linker-flags:\"-L$lib $rpath\"";
    system($cmd) == 0 or die "Failed to build ci_probe: $cmd\n";
}

# CI01: f(x) = (x + x)x via Futhark add -> mul; expected grad=12, baseline=6
my $ci01 = `$probe ci01 2>&1`;
chomp $ci01;
is($ci01, "FORWARD=18 GRAD=12", "CI01: Futhark-backed (x+x)*x preserves derivative=12 (got: $ci01)");

# CI03: destroyed explicit gradient seed must be rejected, not treated as omitted (grad=6)
my $ci03 = `$probe ci03 2>&1`;
my $ci03_rc = $? >> 8;
chomp $ci03;
ok($ci03_rc == 0 && $ci03 =~ /^REJECTED=/, "CI03: destroyed explicit gradient seed rejected (got: $ci03)");

# CI04: exp(x) first and second derivative at x=3
my $ci04 = `$probe ci04 2>&1`;
if ($ci04 =~ /^D1=([^\s]+) D2=([^\s]+)/m) {
    my ($d1, $d2) = ($1, $2);
    my $exp3 = exp(3.0);
    ok(abs($d1 - $exp3) < 1e-10 && abs($d2 - $exp3) < 1e-10,
       "CI04: exp(3) d1=$d1 d2=$d2 ~= $exp3");
} else {
    chomp $ci04;
    fail("CI04: exp(3) probe failed ($ci04)");
}

# CI05: scalar rank-0 sum_dim(0)
my $ci05 = `$probe ci05 2>&1`;
my $ci05_rc = $? >> 8;
chomp $ci05;
ok($ci05_rc == 0 && $ci05 eq "SUM0=3", "CI05: rank-0 scalar sum(dim=0) == 3 (got: $ci05)");

# CI07: smoke_comparator contract
my $ci07 = `$root/tests/contracts/run.sh oracle 2>&1`;
my $ci07_rc = $? >> 8;
ok($ci07_rc == 0, "CI07: smoke_comparator rejects NaN");

done_testing();
