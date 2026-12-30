<?php

/**
 * Trains a spam filter, saves it to a file, and classifies with a second classifier that
 * loads it, as a later request would.
 *
 *     php examples/spam-filter.php
 */

require __DIR__ . '/../vendor/autoload.php';

use Belisoful\Bayesian\Classifier\NaiveBayesClassifier;
use Belisoful\Bayesian\Storage\FileStorage;

$storage = new FileStorage();
$storage->setDirectory(sys_get_temp_dir() . '/php-bayesian-example');

$classifier = new NaiveBayesClassifier();
$classifier->setStorage($storage);
$classifier->setName('comments');
foreach (['Buy cheap watches now!!!', 'Limited time offer, click here', 'Congratulations, you have won a free prize'] as $document) {
	$classifier->trainOne('spam', $document);
}
foreach (['Are we still meeting for lunch tomorrow?', 'I attached the report you asked for', 'Thanks for helping the team with the bug'] as $document) {
	$classifier->trainOne('ham', $document);
}
$classifier->save();

$later = new NaiveBayesClassifier();
$later->setStorage($storage);
$later->load('comments');
foreach (['win a free prize', 'lunch with the team'] as $document) {
	printf("%-22s %-5s %.3f\n", $document, $later->classify($document), max($later->score($document)));
}

$storage->delete('comments');
