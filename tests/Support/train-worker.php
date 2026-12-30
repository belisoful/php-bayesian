<?php

/**
 * Trains documents into an existing per-token model from a process of its own, for the
 * concurrency tests: several run at once on one model, and every count must come out exact.
 *
 *     php train-worker.php <storage-json> <model> <category> <documents-json> [classifier-class] [train|untrain]
 *
 * An exception ends the process with a non-zero status, which the test reports.
 */

require_once(__DIR__ . '/../../vendor/autoload.php');

use Belisoful\Bayesian\Classifier\NaiveBayesClassifier;
use Belisoful\Bayesian\Test\Support\Backends;

[, $storage, $model, $category, $documents] = $argv;
$class = Backends::classifierClass($argv[5] ?? NaiveBayesClassifier::class);
$classifier = new $class();
$classifier->setStorage(Backends::open(json_decode($storage, true, 512, JSON_THROW_ON_ERROR)));
$classifier->load($model);
foreach (json_decode($documents, true, 512, JSON_THROW_ON_ERROR) as $document) {
	if (($argv[6] ?? 'train') === 'untrain') {
		$classifier->untrainOne($category, $document);
	} else {
		$classifier->trainOne($category, $document);
	}
}
