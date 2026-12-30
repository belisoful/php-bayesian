<?php

namespace Belisoful\Bayesian\Test\Unit\Math;

use Belisoful\Bayesian\Math\TfIdf;
use PHPUnit\Framework\TestCase;

class TfIdfTest extends TestCase
{
	public function testIdfOfCommonTermIsLow()
	{
		$common = TfIdf::idf(100, 100);   // appears in every document
		$rare = TfIdf::idf(5, 100);
		self::assertGreaterThan($common, $rare);
	}

	public function testIdfIsAlwaysAtLeastOne()
	{
		$idf = TfIdf::idf(1000, 1000);
		self::assertGreaterThanOrEqual(1.0, $idf);
	}

	public function testIdfOfUnknownTermMatchesSingleOccurrenceIdf()
	{
		$idf = TfIdf::idf(0, 10);
		self::assertEqualsWithDelta(log(11.0 / 1.0) + 1.0, $idf, 1e-9);
	}

	public function testIdfTreatsANegativeDocumentFrequencyAsZero()
	{
		// A storage-backed lookup returns a count, and a missing row must not produce a
		// negative one that would invert the logarithm.
		self::assertSame(TfIdf::idf(0, 10), TfIdf::idf(-5, 10));
	}

	public function testIdfWithEmptyCorpus()
	{
		self::assertSame(1.0, TfIdf::idf(0, 0));
	}

	public function testTermFrequencyOfOne()
	{
		self::assertEqualsWithDelta(1.0 + log(1), TfIdf::termFrequency(1), 1e-9);
	}

	public function testTermFrequencyOfZero()
	{
		self::assertSame(0.0, TfIdf::termFrequency(0));
	}

	public function testTermFrequencyCompressesRepetition()
	{
		$tf1 = TfIdf::termFrequency(1);
		$tf2 = TfIdf::termFrequency(2);
		$tf100 = TfIdf::termFrequency(100);
		self::assertLessThan($tf1 * 100, $tf100);
		self::assertGreaterThan($tf1, $tf2);
	}

	public function testWeightOfAbsentTermIsZero()
	{
		self::assertSame(0.0, TfIdf::weight(0, 1, 10));
	}

	public function testWeightMultipliesTfAndIdf()
	{
		$weight = TfIdf::weight(3, 2, 10);
		$expected = TfIdf::termFrequency(3) * TfIdf::idf(2, 10);
		self::assertEqualsWithDelta($expected, $weight, 1e-9);
	}
}
