<?php

namespace Belisoful\Bayesian\Test\Unit;

use Belisoful\Bayesian\Classifier\ClassifierInterface;
use Belisoful\Bayesian\Classifier\NaiveBayesClassifier;
use Belisoful\Bayesian\Exception\InvalidOperationException;
use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\Recommender;
use Belisoful\Bayesian\RecommenderInterface;
use PHPUnit\Framework\TestCase;

class RecommenderTest extends TestCase
{
	public function testRecommendsByLikelihood()
	{
		$rec = new Recommender();
		$rec->setPositiveCategory('liked');
		$rec->getClassifier()->trainOne('liked', 'red shoes blue sneakers leather boots');
		$rec->getClassifier()->trainOne('ignored', 'red hat blue scarf leather belt');

		$top = $rec->recommend(['red shoes'], ['red sneakers', 'blue sneakers', 'red hat', 'leather wallet']);
		self::assertNotEmpty($top);
		$best = array_key_first($top);
		// The best candidate is whichever looks most like "liked" (red shoes, blue sneakers)
		// and least like "ignored" (red hat).
		self::assertContains($best, ['red sneakers', 'blue sneakers']);
		// The scores are sorted descending.
		$previous = INF;
		foreach ($top as $candidate => $score) {
			self::assertLessThanOrEqual($previous, $score);
			$previous = $score;
		}
	}

	public function testEmptyCandidatesThrows()
	{
		$rec = new Recommender();
		$this->expectException(InvalidValueException::class);
		$rec->recommend(['item'], []);
	}

	public function testReturnsEmptyForUnknownPositiveCategory()
	{
		$rec = new Recommender();
		$rec->setPositiveCategory('nonexistent');
		$rec->getClassifier()->trainOne('liked', 'shoes');
		$rec->getClassifier()->trainOne('ignored', 'hat');
		// A positive category the classifier was never trained on would score every candidate
		// 0.0; that is a misconfiguration and is reported rather than ranked.
		try {
			$rec->recommend(['shoes'], ['shoes', 'hat']);
			self::fail('expected exception');
		} catch (InvalidOperationException $e) {
			self::assertSame('bayesian_recommender_category_unknown', $e->getErrorCode());
			self::assertStringContainsString('nonexistent', $e->getMessage());
		}
	}

	public function testSetClassifierReplacesDefault()
	{
		$rec = new Recommender();
		$custom = new NaiveBayesClassifier();
		$custom->trainOne('liked', 'foo bar');
		$custom->trainOne('ignored', 'baz qux');
		$rec->setClassifier($custom);
		self::assertSame($custom, $rec->getClassifier());
	}

	public function testImplementsRecommenderInterface()
	{
		$rec = new Recommender();
		self::assertInstanceOf(RecommenderInterface::class, $rec);
	}

	public function testDefaultClassifierIsNaiveBayes()
	{
		$rec = new Recommender();
		self::assertInstanceOf(ClassifierInterface::class, $rec->getClassifier());
		self::assertInstanceOf(NaiveBayesClassifier::class, $rec->getClassifier());
	}

	public function testSetPositiveCategory()
	{
		$rec = new Recommender();
		$rec->setPositiveCategory('clicked');
		self::assertSame('clicked', $rec->getPositiveCategory());
	}

	public function testNumericStringCandidatesAreScored()
	{
		$rec = new Recommender();
		$rec->getClassifier()->trainOne('liked', ['2024', 'shoes', 'red']);
		$rec->getClassifier()->trainOne('ignored', ['1999', 'hat', 'blue']);
		$scores = $rec->recommend(['red'], ['2024', '1999', '42']);
		self::assertCount(3, $scores);
		// PHP turns numeric-string keys into ints; compare as strings.
		self::assertEqualsCanonicalizing(['2024', '1999', '42'], array_map('strval', array_keys($scores)));
		self::assertGreaterThan($scores[1999], $scores[2024]);
		foreach ($scores as $score) {
			self::assertIsFloat($score);
		}
	}

	public function testBlankAndWhitespaceCandidatesAreIgnored()
	{
		$rec = new Recommender();
		$rec->getClassifier()->trainOne('liked', 'red shoes');
		$rec->getClassifier()->trainOne('ignored', 'blue hat');
		$scores = $rec->recommend(['red'], ['', '   ', "\t", 'shoes', ' hat ']);
		self::assertEqualsCanonicalizing(['shoes', 'hat'], array_keys($scores));
		self::assertArrayNotHasKey('', $scores);
	}

	public function testAllBlankCandidatesThrows()
	{
		$rec = new Recommender();
		$rec->getClassifier()->trainOne('liked', 'red shoes');
		$rec->getClassifier()->trainOne('ignored', 'blue hat');
		try {
			$rec->recommend(['red'], ['', '  ', "\n"]);
			self::fail('expected exception');
		} catch (InvalidValueException $e) {
			self::assertSame('bayesian_recommendation_candidates_empty', $e->getErrorCode());
		}
	}

	public function testDuplicateCandidatesAreScoredOnce()
	{
		$rec = new Recommender();
		$rec->getClassifier()->trainOne('liked', 'red shoes');
		$rec->getClassifier()->trainOne('ignored', 'blue hat');
		$scores = $rec->recommend(['red'], ['shoes', 'shoes', ' shoes ', 'hat']);
		self::assertCount(2, $scores);
	}

	public function testUntrainedClassifierThrowsNotTrained()
	{
		$rec = new Recommender();
		try {
			$rec->recommend(['red'], ['shoes', 'hat']);
			self::fail('expected exception');
		} catch (InvalidOperationException $e) {
			self::assertSame('bayesian_classifier_not_trained', $e->getErrorCode());
		}
	}

	public function testEmptyCandidatesThrowsBeforeTrainingCheck()
	{
		$rec = new Recommender();
		self::assertFalse($rec->getClassifier()->getIsTrained());
		try {
			$rec->recommend(['red'], []);
			self::fail('expected exception');
		} catch (InvalidValueException $e) {
			self::assertSame('bayesian_recommendation_candidates_empty', $e->getErrorCode());
		}
	}

	public function testEmptyContextScoresCandidatesAlone()
	{
		$rec = new Recommender();
		$rec->getClassifier()->trainOne('liked', 'red shoes');
		$rec->getClassifier()->trainOne('ignored', 'blue hat');
		$scores = $rec->recommend([], ['shoes', 'hat']);
		self::assertCount(2, $scores);
		self::assertGreaterThan($scores['hat'], $scores['shoes']);
	}
}
