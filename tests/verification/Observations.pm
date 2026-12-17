package Observations;
use strict;
use warnings;
use Exporter 'import';

our @EXPORT_OK = qw(parse_result_lines parse_obs_lines verify_inventory compare_observations);

my %DTYPES = map { $_ => 1 } qw(f32 f64 i32 i64);
my %INT_LIMIT = (
    i64 => ['9223372036854775808', '9223372036854775807'],
    i32 => ['2147483648', '2147483647'],
);

# Strict lexical validation happens before any numeric conversion so malformed
# tokens cannot silently become numbers through Perl's leading-prefix coercion.
sub _is_integer_token {
    my ($t) = @_;
    return defined($t) && $t =~ /\A[+-]?[0-9]+\z/;
}

sub _canonical_integer {
    my ($t) = @_;
    my $neg = ($t =~ s/\A-//) ? 1 : 0;
    $t =~ s/\A\+//;
    $t =~ s/\A0+(?=[0-9])//;
    $t = '0' if $t eq '';
    return ($neg && $t ne '0') ? "-$t" : $t;
}

sub _integer_in_range {
    my ($canon, $dtype) = @_;
    my ($neg, $digits) = $canon =~ /\A(-?)([0-9]+)\z/;
    return 0 unless defined $digits;
    my $bound = $neg ? $INT_LIMIT{$dtype}[0] : $INT_LIMIT{$dtype}[1];
    return 0 unless defined $bound;
    return 1 if length($digits) < length($bound);
    return 0 if length($digits) > length($bound);
    return $digits le $bound;
}

sub _is_float_token {
    my ($t) = @_;
    return 0 unless defined($t) && length($t);
    return 1 if $t =~ /\A[+-]?(?:nan|inf|infinity)\z/i;
    return $t =~ /\A[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?)|(?:\.[0-9]+))(?:[eE][+-]?[0-9]+)?\z/;
}

sub _parse_float_token {
    my ($t) = @_;
    if ($t =~ /\A[+-]?nan\z/i) {
        return 9**9**9 - 9**9**9;
    }
    if ($t =~ /\A([+-]?)(?:inf|infinity)\z/i) {
        return $1 eq '-' ? -(9**9**9) : (9**9**9);
    }
    return 0 + $t;
}

sub _is_obs_token {
    my ($t) = @_;
    return 1 if _is_integer_token($t) || _is_float_token($t);
    return 0;
}

sub _is_nan {
    my ($x) = @_;
    return $x != $x;
}

sub _is_inf {
    my ($x) = @_;
    return !$x ? 0 : (abs($x) == 9**9**9);
}

sub _is_neg_zero {
    my ($x) = @_;
    return $x == 0 && sprintf("%g", $x) eq '-0';
}

sub _canonical_compare_integer {
    my ($v) = @_;
    return undef unless defined $v;
    my $s = "$v";
    return _canonical_integer($s) if _is_integer_token($s);
    if ($s =~ /\A[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\z/) {
        my $num = 0 + $s;
        return undef if $num != int($num);
        return _canonical_integer(sprintf('%.0f', $num));
    }
    return undef;
}

# Parse Odin RESULT records. Returns a hash:
#   passed      => saw ODIN_TESTS_PASSED or ODIN_NATIVE_PASSED
#   results     => { name => { dtype, shape, values } }
#   duplicates  => [ names seen more than once ]
#   malformed   => [ diagnostic strings ]
# Integer values are canonical decimal strings to preserve exact i64/i32 values.
# Float values are validated and then converted to Perl numeric values.
sub parse_result_lines {
    my ($text) = @_;
    my %results;
    my @duplicates;
    my @malformed;
    my $saw_pass = 0;
    for my $line (split /\r?\n/, $text) {
        $saw_pass = 1 if $line eq 'ODIN_TESTS_PASSED' || $line eq 'ODIN_NATIVE_PASSED';
        next unless $line =~ /^RESULT\s+/;
        my @parts = split /\s+/, $line;
        if (@parts < 5) {
            push @malformed, "short RESULT line: $line";
            next;
        }
        my ($name, $dtype, $rank) = @parts[1, 2, 3];
        if (!$DTYPES{$dtype}) {
            push @malformed, "unknown dtype in $name: $dtype";
            next;
        }
        if ($rank !~ /^[0-9]+$/) {
            push @malformed, "bad rank in $name";
            next;
        }
        if (@parts < 5 + $rank) {
            push @malformed, "missing shape fields in $name";
            next;
        }
        my @shape = @parts[4 .. 4 + $rank - 1];
        if (grep { !/^[0-9]+$/ } @shape) {
            push @malformed, "bad shape field in $name";
            next;
        }
        my $count = $parts[4 + $rank];
        if ($count !~ /^[0-9]+$/) {
            push @malformed, "bad count in $name";
            next;
        }
        my $numel = 1;
        $numel *= $_ for @shape;
        if ($numel != $count) {
            push @malformed, "shape/count mismatch in $name";
            next;
        }
        my @raw = @parts[5 + $rank .. $#parts];
        if (@raw != $count) {
            push @malformed, "count mismatch in $name";
            next;
        }
        my @vals;
        my $bad = 0;
        for my $tok (@raw) {
            if ($dtype eq 'i64' || $dtype eq 'i32') {
                if (!_is_integer_token($tok)) {
                    push @malformed, "malformed $dtype token in $name: $tok";
                    $bad = 1;
                    last;
                }
                my $canon = _canonical_integer($tok);
                if (!_integer_in_range($canon, $dtype)) {
                    push @malformed, "out-of-range $dtype token in $name: $tok";
                    $bad = 1;
                    last;
                }
                push @vals, $canon;
            } else {
                if (!_is_float_token($tok)) {
                    push @malformed, "malformed $dtype token in $name: $tok";
                    $bad = 1;
                    last;
                }
                push @vals, _parse_float_token($tok);
            }
        }
        next if $bad;
        if (exists $results{$name}) {
            push @duplicates, $name;
            next;
        }
        $results{$name} = {
            dtype  => $dtype,
            shape  => \@shape,
            values => \@vals,
        };
    }
    return {
        passed     => $saw_pass,
        results    => \%results,
        duplicates => \@duplicates,
        malformed  => \@malformed,
    };
}

# Parse OBS <name> <value...> records from probes. Values remain strings, but
# every token must be a valid numeric observation before admission.
sub parse_obs_lines {
    my ($text) = @_;
    my %results;
    my @duplicates;
    my @malformed;
    for my $line (split /\r?\n/, $text) {
        next unless $line =~ /^OBS\s+/;
        my @parts = split /\s+/, $line;
        if (@parts < 3) {
            push @malformed, "short OBS line: $line";
            next;
        }
        my $name = $parts[1];
        my @vals = @parts[2 .. $#parts];
        if (grep { !_is_obs_token($_) } @vals) {
            push @malformed, "malformed OBS numeric token in $name";
            next;
        }
        if (exists $results{$name}) {
            push @duplicates, $name;
            next;
        }
        $results{$name} = \@vals;
    }
    return {
        results    => \%results,
        duplicates => \@duplicates,
        malformed  => \@malformed,
    };
}

# Independently specified inventories must match exactly: no missing, duplicate
# or unexpected observations may silently reduce coverage.
sub verify_inventory {
    my ($parsed, $expected_names, $label) = @_;
    my @problems;
    push @problems, "malformed records: @{$parsed->{malformed}}"
        if $parsed->{malformed} && @{$parsed->{malformed}};
    push @problems, "duplicate observations: @{$parsed->{duplicates}}"
        if $parsed->{duplicates} && @{$parsed->{duplicates}};
    my %expected = map { $_ => 1 } @{$expected_names};
    my %got = %{$parsed->{results}};
    my @missing = sort grep { !exists $got{$_} } keys %expected;
    my @unexpected = sort grep { !exists $expected{$_} } keys %got;
    push @problems, "missing: @missing" if @missing;
    push @problems, "unexpected: @unexpected" if @unexpected;
    return (@problems == 0) ? (1, "") : (0, join("; ", @problems));
}

# Compare parsed observations against Odin/PyTorch expectations. Integer
# observations are compared as exact canonical decimal strings, never as
# floating-point numbers.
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
            my $as = _canonical_compare_integer($a);
            my $bs = _canonical_compare_integer($b);
            if (!defined($as) || !defined($bs) || $as ne $bs) {
                return (0, "integer mismatch at $i: " . (defined $a ? $a : 'undef') .
                            " != " . (defined $b ? $b : 'undef'));
            }
            next;
        }
        if (_is_nan($a) || _is_nan($b)) {
            if ($nan_eq && _is_nan($a) && _is_nan($b)) {
                next;
            }
            return (0, "NaN mismatch at $i: got=$a exp=$b");
        }
        if (_is_inf($a) || _is_inf($b)) {
            if ($a == $b) {
                next;
            }
            return (0, "Inf mismatch at $i: got=$a exp=$b");
        }
        if ($check_signed_zero && $a == 0 && $b == 0) {
            if (_is_neg_zero($a) != _is_neg_zero($b)) {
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

1;
