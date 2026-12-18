<?php

declare(strict_types=1);

require_once __DIR__ . '/../lib.php';

function assert_true(bool $cond, string $msg): void
{
    if (!$cond) {
        fwrite(STDERR, "FAIL: {$msg}\n");
        exit(1);
    }
}

$valid = validate_predict_payload([
    'Init_Win_bytes_forward' => 0.0,
    'Flow IAT Max' => 99400000.0,
    'Max Packet Length' => 5792.0,
    'Avg Bwd Segment Size' => 1656.428571,
]);
assert_true($valid['ok'] === true, 'Valid payload should pass');

$empty = validate_predict_payload([]);
assert_true($empty['ok'] === false, 'Empty payload should fail');

$listPayload = validate_predict_payload([1, 2, 3]);
assert_true($listPayload['ok'] === false, 'JSON list should fail');

$nonNumeric = validate_predict_payload(['Max Packet Length' => 'abc']);
assert_true($nonNumeric['ok'] === false, 'Non-numeric feature should fail');

echo "All PHP API unit checks passed!\n";
