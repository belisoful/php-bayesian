<?php

namespace Belisoful\Bayesian\Test\Unit;

use Belisoful\Bayesian\Classifier\NaiveBayesClassifier;
use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\Recommender;
use Belisoful\Bayesian\Tagger;
use Belisoful\Bayesian\Tokenizer\NGramTokenizer;
use PHPUnit\Framework\TestCase;

/**
 * What a document may cost: an outsider chooses it, so its size and the number of different
 * words in it, which PHP's arrays can be made to handle in quadratic time, have limits.
 */
class DocumentLimitsTest extends TestCase
{
	private function classifier(): NaiveBayesClassifier
	{
		$classifier = new NaiveBayesClassifier();
		$classifier->trainOne('spam', 'cheap pills');
		$classifier->trainOne('ham', 'team meeting');
		return $classifier;
	}

	private function assertTooLarge(callable $call, string $unit): void
	{
		try {
			$call();
			self::fail('expected exception');
		} catch (InvalidValueException $e) {
			self::assertSame('bayesian_document_too_large', $e->getErrorCode());
			self::assertStringContainsString($unit, $e->getMessage());
		}
	}

	public function testADocumentOfTooManyBytesIsRefusedEverywhere(): void
	{
		$classifier = $this->classifier();
		self::assertSame(NaiveBayesClassifier::DEFAULT_MAX_DOCUMENT_BYTES, $classifier->getMaxDocumentBytes());
		$classifier->setMaxDocumentBytes(20);
		self::assertSame('spam', $classifier->classify('cheap pills cheap'));
		$long = 'cheap pills cheap pills';
		foreach ([
			fn () => $classifier->classify($long),
			fn () => $classifier->score($long),
			fn () => $classifier->trainOne('spam', $long),
			fn () => $classifier->untrainOne('spam', $long),
		] as $call) {
			$this->assertTooLarge($call, 'bytes');
		}
		self::assertSame(2, $classifier->getVocabulary()->getTotalDocuments());
		$classifier->setMaxDocumentBytes(0);
		self::assertSame('spam', $classifier->classify($long));
	}

	public function testADocumentOfTooManyDistinctTokensIsRefused(): void
	{
		$classifier = $this->classifier();
		self::assertSame(NaiveBayesClassifier::DEFAULT_MAX_DOCUMENT_TOKENS, $classifier->getMaxDocumentTokens());
		$classifier->setMaxDocumentTokens(2);
		self::assertSame('spam', $classifier->classify('cheap pills cheap pills cheap'));
		$this->assertTooLarge(fn () => $classifier->classify('cheap pills now'), 'distinct tokens');
		$this->assertTooLarge(fn () => $classifier->trainOne('spam', ['one', 'two', 'three']), 'distinct tokens');
		$classifier->setMaxDocumentTokens(0);
		self::assertSame('spam', $classifier->classify('cheap pills now'));
	}

	public function testNumbersThatCollideInAHashTableAreCutOffByDefault(): void
	{
		$document = '';
		for ($i = 0; $i < 20000; $i++) {
			$document .= ($i * 4294967296) . ' ';
		}
		$this->assertTooLarge(fn () => $this->classifier()->classify(substr($document, 0, 200000)), 'distinct tokens');
	}

	public function testTheTaggerAndTheRecommenderKeepTheLimits(): void
	{
		$tagger = new Tagger();
		$tagger->train(['php'], 'elephant code');
		$tagger->getClassifier()->setMaxDocumentTokens(2);
		$this->assertTooLarge(fn () => $tagger->tag('one two three'), 'distinct tokens');

		$recommender = new Recommender();
		$recommender->getClassifier()->trainOne('liked', 'red');
		$recommender->getClassifier()->trainOne('ignored', 'blue');
		$recommender->getClassifier()->setMaxDocumentTokens(2);
		$this->assertTooLarge(fn () => $recommender->recommend(['one', 'two', 'three'], ['red']), 'distinct tokens');
	}

	public function testNGramsTakeTimeInProportionToTheText(): void
	{
		$tokenizer = new NGramTokenizer();
		$tokenizer->tokenize(str_repeat('é', 1000));
		$start = getrusage();
		self::assertCount(100002, $tokenizer->tokenize(str_repeat('é', 100000)));
		$end = getrusage();
		self::assertIsArray($start);
		self::assertIsArray($end);
		$seconds = $end['ru_utime.tv_sec'] - $start['ru_utime.tv_sec'] + ($end['ru_utime.tv_usec'] - $start['ru_utime.tv_usec']) / 1e6;
		self::assertLessThan(5.0, $seconds, 'finding each character from the start of the text took many times this');
	}

	public function testAnNGramWidthThatWouldExhaustTheMemoryIsRefused(): void
	{
		$tokenizer = new NGramTokenizer();
		try {
			$tokenizer->setN(1000000);
			self::fail('expected exception');
		} catch (InvalidValueException $e) {
			self::assertSame('bayesian_tokenizer_width_invalid', $e->getErrorCode());
		}
		$tokenizer->setN(NGramTokenizer::MAX_N);
		$this->assertTooLarge(fn () => $tokenizer->tokenize(str_repeat('ab', 1 << 19)), 'n-gram characters');
	}

	public function testUnknownWordsThatCollideAreNotCountedForEveryCandidate(): void
	{
		$context = '';
		for ($i = 1; strlen($context) < 65000; $i++) {
			$context .= ($i * 131072) . ' ';
		}
		$recommender = new Recommender();
		$recommender->getClassifier()->trainOne('liked', 'red shoes');
		$recommender->getClassifier()->trainOne('ignored', 'blue hat');
		$start = getrusage();
		$scores = $recommender->recommend([$context], array_map(static fn (int $i): string => 'red c' . $i, range(1, 100)));
		$end = getrusage();
		self::assertCount(100, $scores);
		self::assertIsArray($start);
		self::assertIsArray($end);
		$seconds = $end['ru_utime.tv_sec'] - $start['ru_utime.tv_sec'] + ($end['ru_utime.tv_usec'] - $start['ru_utime.tv_usec']) / 1e6;
		self::assertLessThan(3.0, $seconds, 'counting them for each of the candidates took ten');
	}
}
