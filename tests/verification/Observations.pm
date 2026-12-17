package Observations;
use strict;
use warnings;
use Exporter 'import';

our @EXPORT_OK = qw(parse_result_lines parse_obs_lines verify_inventory);

# Parse Odin RESULT records. Returns a hash:
#   passed      => saw ODIN_TESTS_PASSED or ODIN_NATIVE_PASSED
#   results     => { name => { dtype, shape, values } }
#   duplicates  => [ names seen more than once ]
#   malformed   => [ diagnostic strings ]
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
        if ($rank !~ /^\d+$/) {
            push @malformed, "bad rank in $name";
            next;
        }
        if (@parts < 5 + $rank) {
            push @malformed, "missing shape fields in $name";
            next;
        }
        my @shape = @parts[4 .. 4 + $rank - 1];
        my $count = $parts[4 + $rank];
        if ($count !~ /^\d+$/) {
            push @malformed, "bad count in $name";
            next;
        }
        my @vals = @parts[5 + $rank .. $#parts];
        if (@vals != $count) {
            push @malformed, "count mismatch in $name";
            next;
        }
        @vals = map { 0 + $_ } @vals;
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

# Parse OBS <name> <value...> records from convergence probes.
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

1;
