<?php

declare(strict_types=1);

/**
 * Validate decoded JSON body for /predict before forwarding to the ML engine.
 *
 * @return array{ok: bool, error?: string}
 */
function validate_predict_payload(mixed $decoded): array
{
    if (!is_array($decoded) || array_is_list($decoded)) {
        return ['ok' => false, 'error' => 'JSON object body required'];
    }
    if (count($decoded) === 0) {
        return ['ok' => false, 'error' => 'Feature object cannot be empty'];
    }
    foreach ($decoded as $key => $val) {
        if (!is_string($key) || (!is_int($val) && !is_float($val))) {
            return ['ok' => false, 'error' => "Feature '{$key}' must be numeric"];
        }
        if (is_nan((float) $val) || is_infinite((float) $val)) {
            return ['ok' => false, 'error' => "Feature '{$key}' must be finite"];
        }
    }
    return ['ok' => true];
}

/**
 * Forward an HTTP request to the upstream Python Flask ML backend.
 *
 * @return array{status: int, data: array<string, mixed>}
 */
function forward_ml_request(string $method, string $url, ?string $rawBody = null): array
{
    $headers = ["Accept: application/json"];
    $options = [
        'method' => $method,
        'ignore_errors' => true,
        'timeout' => 10,
    ];
    if ($rawBody !== null) {
        $headers[] = "Content-Type: application/json";
        $options['content'] = $rawBody;
    }
    $options['header'] = implode("\r\n", $headers);

    $ctx = stream_context_create(['http' => $options]);
    $response = @file_get_contents($url, false, $ctx);

    if ($response === false) {
        return [
            'status' => 503,
            'data' => [
                'error' => 'ML inference service unavailable',
                'gateway' => 'php-8',
            ],
        ];
    }

    $status = 200;
    if (isset($http_response_header[0]) && preg_match('/\s(\d{3})\s/', $http_response_header[0], $m)) {
        $status = (int) $m[1];
    }

    $decoded = json_decode($response, true);
    if (!is_array($decoded)) {
        return [
            'status' => 502,
            'data' => [
                'error' => 'Invalid JSON returned by ML backend',
                'gateway' => 'php-8',
            ],
        ];
    }

    $decoded['gateway'] = 'php-8';
    return ['status' => $status, 'data' => $decoded];
}
