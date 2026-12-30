<?php

namespace Belisoful\Bayesian\Test\Unit\Classifier;

use Belisoful\Bayesian\Classifier\ComplementNaiveBayes;
use Belisoful\Bayesian\Classifier\NaiveBayesClassifier;
use Belisoful\Bayesian\Exception\BayesianException;
use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\Storage\MemoryStorage;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;

/**
 * A stored model that is damaged, or was made to do harm, is refused with an error of this
 * library, and the classifier stays what it was.
 */
class RefusedModelTest extends TestCase
{
	/** @return array<string, mixed> */
	private function payload(): array
	{
		$classifier = new NaiveBayesClassifier();
		$classifier->trainOne('spam', 'cheap pills');
		$classifier->trainOne('ham', 'team meeting');
		return $this->state($classifier);
	}

	/** @return array<string, mixed> What the classifier would save. */
	private function state(NaiveBayesClassifier $classifier): array
	{
		$copy = clone $classifier;
		$storage = new MemoryStorage();
		$copy->setStorage($storage);
		$copy->setName('m');
		$copy->save();
		return $storage->load('m') ?? [];
	}

	/** @return array<string, array{0: \Closure(array<string, mixed>): array<string, mixed>, 1: string}> */
	public static function damage(): array
	{
		return [
			'infinite alpha' => [static fn (array $p) => ['alpha' => INF] + $p, 'bayesian_alpha_invalid'],
			'huge alpha' => [static fn (array $p) => ['alpha' => 1e308] + $p, 'bayesian_alpha_invalid'],
			'document total' => [static fn (array $p) => ['totalDocuments' => PHP_INT_MAX] + $p, 'bayesian_model_damaged'],
			'tokenizer that is no tokenizer' => [static fn (array $p) => ['tokenizer' => ['class' => \ArrayObject::class, 'config' => []]] + $p, 'bayesian_tokenizer_class_invalid'],
			'tokenizer that is not there' => [static fn (array $p) => ['tokenizer' => ['class' => 'Gone\\Tokenizer', 'config' => []]] + $p, 'bayesian_tokenizer_class_invalid'],
			'n-gram width' => [static fn (array $p) => ['tokenizer' => ['class' => 'ngram', 'config' => ['n' => 100000000]]] + $p, 'bayesian_tokenizer_width_invalid'],
		];
	}

	/** @param \Closure(array<string, mixed>): array<string, mixed> $damage */
	#[DataProvider('damage')]
	public function testARefusedModelLeavesTheClassifierAsItWas(\Closure $damage, string $code): void
	{
		$storage = new MemoryStorage();
		$storage->save('damaged', $damage($this->payload()));
		$classifier = new NaiveBayesClassifier();
		$classifier->setStorage($storage);
		$classifier->setName('own');
		$classifier->trainOne('cats', 'purr meow');
		$classifier->trainOne('dogs', 'bark woof');
		$before = $this->state($classifier);
		try {
			$classifier->load('damaged');
			self::fail('expected exception');
		} catch (InvalidValueException $e) {
			self::assertSame($code, $e->getErrorCode());
		}
		self::assertSame('own', $classifier->getName());
		self::assertSame($before, $this->state($classifier));
		self::assertSame('cats', $classifier->classify('purr'));
	}

	public function testNoRandomChangeOfAModelCausesAnotherKindOfError(): void
	{
		mt_srand(20);
		$values = [null, true, -1, PHP_INT_MAX, 1e300, NAN, INF, '', "\xff", 'x', '12', [], [[]], ['a' => 1], [null], new \stdClass()];
		$change = static function (array $data) use (&$change, $values): array {
			$key = array_rand($data);
			$data[$key] = is_array($data[$key]) && $data[$key] !== [] && mt_rand(0, 3) > 0 ? $change($data[$key]) : $values[mt_rand(0, count($values) - 1)];
			return $data;
		};
		$refused = 0;
		for ($i = 0; $i < 3000; $i++) {
			$classifier = $i % 2 ? new NaiveBayesClassifier() : new ComplementNaiveBayes();
			$classifier->trainOne('spam', 'cheap pills');
			$classifier->trainOne('ham', 'team meeting');
			try {
				$storage = new MemoryStorage();
				$storage->save('m', $change($this->state($classifier)));
				$classifier->setStorage($storage);
				$classifier->load('m');
				foreach ($classifier->score('cheap team') as $score) {
					self::assertTrue(is_finite($score));
				}
				$classifier->trainOne('spam', 'cheap');
			} catch (BayesianException) {
				$refused++;
			}
		}
		self::assertGreaterThan(0, $refused);
	}

	public function testATokenThatIsNotUtf8IsRefusedWhenItIsTrained(): void
	{
		$classifier = new NaiveBayesClassifier();
		$classifier->setStorage(new MemoryStorage());
		$classifier->setName('m');
		$classifier->trainOne('spam', 'cheap');
		try {
			$classifier->trainOne('ham', ["\xff\xfe"]);
			self::fail('expected exception');
		} catch (InvalidValueException $e) {
			self::assertSame('bayesian_document_token_invalid', $e->getErrorCode());
		}
		$classifier->save();
		self::assertSame(1, $classifier->getVocabulary()->getTotalDocuments());
	}

	public function testACategoryThatNoStorageCanHoldIsRefused(): void
	{
		$classifier = new NaiveBayesClassifier();
		foreach (["a\0b", "a\xff"] as $category) {
			try {
				$classifier->trainOne($category, 'cheap');
				self::fail('expected exception');
			} catch (InvalidValueException $e) {
				self::assertSame('bayesian_category_invalid', $e->getErrorCode());
			}
		}
	}
}
