<?php

declare(strict_types=1);

require_once __DIR__ . '/lib.php';

header('Access-Control-Allow-Origin: *');
header('Access-Control-Allow-Methods: GET, POST, OPTIONS');
header('Access-Control-Allow-Headers: Content-Type');
header('Content-Type: application/json; charset=utf-8');

$method = $_SERVER['REQUEST_METHOD'] ?? 'GET';
if ($method === 'OPTIONS') {
    http_response_code(204);
    exit;
}

$path = parse_url($_SERVER['REQUEST_URI'] ?? '/', PHP_URL_PATH) ?: '/';
$mlBase = rtrim(getenv('ML_SERVICE_URL') ?: 'http://127.0.0.1:5000', '/');

if ($method === 'GET' && $path === '/health') {
    $res = forward_ml_request('GET', $mlBase . '/health');
    http_response_code($res['status']);
    echo json_encode($res['data']);
    exit;
}

if ($method === 'GET' && $path === '/schema') {
    $res = forward_ml_request('GET', $mlBase . '/schema');
    http_response_code($res['status']);
    echo json_encode($res['data']);
    exit;
}

if ($method === 'GET' && $path === '/analysis') {
    $res = forward_ml_request('GET', $mlBase . '/analysis');
    http_response_code($res['status']);
    echo json_encode($res['data']);
    exit;
}

if ($method === 'POST' && $path === '/predict') {
    $rawBody = file_get_contents('php://input') ?: '';
    $decoded = json_decode($rawBody, true);
    $check = validate_predict_payload($decoded);
    if (!$check['ok']) {
        http_response_code(400);
        echo json_encode(['error' => $check['error'], 'gateway' => 'php-8']);
        exit;
    }

    $res = forward_ml_request('POST', $mlBase . '/predict', $rawBody);
    http_response_code($res['status']);
    echo json_encode($res['data']);
    exit;
}

http_response_code(404);
echo json_encode(['error' => 'Route not found', 'path' => $path, 'gateway' => 'php-8']);
