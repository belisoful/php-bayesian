<?php

/**
 * Keeps a model's histograms maintained from a process of its own until a file appears, as the
 * one worker of a deployment in the deferred or periodic histogram mode would.
 *
 *     php maintain-worker.php <storage-json> <model> <stop-file>
 */

require_once(__DIR__ . '/../../vendor/autoload.php');

use Belisoful\Bayesian\Test\Support\Backends;

[, $storage, $model, $stopFile] = $argv;
$storage = Backends::open(json_decode($storage, true, 512, JSON_THROW_ON_ERROR));
$deadline = microtime(true) + 120;
while (!file_exists($stopFile) && microtime(true) < $deadline) {
	$storage->maintainTokenHistograms($model, 50);
	usleep(2000);
}
