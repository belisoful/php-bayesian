<?php

namespace Belisoful\Bayesian\Test\Unit;

use Belisoful\Bayesian\Classifier\BernoulliNaiveBayes;
use Belisoful\Bayesian\Classifier\ComplementNaiveBayes;
use Belisoful\Bayesian\Classifier\MultinomialNaiveBayes;
use Belisoful\Bayesian\Classifier\NaiveBayesClassifier;
use Belisoful\Bayesian\Storage\FileStorage;
use Belisoful\Bayesian\Storage\MemoryStorage;
use Belisoful\Bayesian\Storage\RedisStorage;
use Belisoful\Bayesian\Storage\Sql\PdoConnection;
use Belisoful\Bayesian\Storage\SqlStorage;
use Belisoful\Bayesian\Storage\StorageInterface;
use Belisoful\Bayesian\Tagger;
use Belisoful\Bayesian\Test\Support\Backends;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;

/**
 * Loads models that released versions of prado-bayesian saved and compares every score with
 * the one that release computed (see tests/fixtures/generate.php).
 *
 * The scores of 0.2.0 must be the same to the last bit, but for Windows: its log() and exp()
 * round some results the other way, which moves a score by a unit in the last place.  0.1.0 summed the aggregates of the
 * Bernoulli and Complement models in another order, so its scores differ from 0.2.0's by up to
 * 1.2e-13.
 */
class SavedModelsTest extends TestCase
{
	/** How far a score of 0.2.0 may be from the one stored. */
	private const EXACT = PHP_OS_FAMILY === 'Windows' ? 1e-14 : 0.0;

	private const CLASSES = [
		'naive-bayes' => NaiveBayesClassifier::class,
		'multinomial-naive-bayes' => MultinomialNaiveBayes::class,
		'bernoulli-naive-bayes' => BernoulliNaiveBayes::class,
		'complement-naive-bayes' => ComplementNaiveBayes::class,
	];

	/** @var string[] Files to remove after the test. */
	private array $files = [];

	protected function tearDown(): void
	{
		foreach ($this->files as $file) {
			@unlink($file);
		}
	}

	public static function versions(): array
	{
		return ['0.1.0' => ['v0.1.0', 1e-12], '0.2.0' => ['v0.2.0', self::EXACT]];
	}

	private static function directory(string $version): string
	{
		return __DIR__ . '/../fixtures/' . $version;
	}

	/** @return array<string, mixed> */
	private static function expected(string $version): array
	{
		return json_decode((string) file_get_contents(self::directory($version) . '/expected.json'), true, 512, JSON_THROW_ON_ERROR);
	}

	/** @param array<string, mixed> $model */
	private function assertScores(array $model, StorageInterface $storage, string $name, float $delta): NaiveBayesClassifier
	{
		$class = self::CLASSES[$model['kind']];
		$classifier = new $class();
		$classifier->setStorage($storage);
		$classifier->load($name);
		self::assertSame((float) $model['alpha'], $classifier->getAlpha(), $name);
		self::assertNotEmpty($model['documents']);
		foreach ($model['documents'] as $document) {
			$scores = $classifier->score($document['document']);
			self::assertSame($document['class'], $classifier->classify($document['document']), $name);
			self::assertSame(array_column($document['scores'], 0), array_map('strval', array_keys($scores)), $name);
			foreach ($document['scores'] as [$category, $score]) {
				self::assertEqualsWithDelta((float) $score, $scores[$category], $delta, "{$name}: {$category}");
			}
		}
		return $classifier;
	}

	#[DataProvider('versions')]
	public function testFileModelsScoreTheSame(string $version, float $delta): void
	{
		$storage = new FileStorage();
		$storage->setDirectory(self::directory($version) . '/payload');
		$models = self::expected($version)['models'];
		self::assertCount(24, $models);
		foreach ($models as $name => $model) {
			$classifier = $this->assertScores($model, $storage, $name, $delta);
			// Saved again by this library, it is in the new format and scores the same.
			$memory = new MemoryStorage();
			$classifier->setStorage($memory);
			$classifier->save();
			self::assertStringNotContainsString('Prado', (string) json_encode($memory->load($name)));
			$this->assertScores($model, $memory, $name, $delta);
		}
	}

	#[DataProvider('versions')]
	public function testSqlModelsScoreTheSame(string $version, float $delta): void
	{
		Backends::requireBackend($this, extension_loaded('pdo_sqlite'), 'pdo_sqlite not available');
		$file = sys_get_temp_dir() . '/bayesian-saved-' . uniqid('', true) . '.sqlite';
		copy(self::directory($version) . '/models.sqlite', $file);
		$this->files[] = $file;
		$storage = new SqlStorage(new PdoConnection('sqlite:' . $file));
		$storage->setMode(SqlStorage::MODE_TOKEN);
		$loaded = 0;
		foreach (self::expected($version)['models'] as $name => $model) {
			if ($storage->exists($name)) {
				$this->assertScores($model, $storage, $name, $delta);
				$loaded++;
			}
		}
		self::assertSame(8, $loaded);
	}

	public function testRedisModelsScoreTheSame(): void
	{
		Backends::requireBackend($this, extension_loaded('redis'), 'redis extension not available');
		$prefix = 'fixture-' . uniqid('', true) . ':';
		$storage = new RedisStorage();
		$storage->setPort(Backends::redisPort());
		$storage->setTimeout(0.5);
		$storage->setKeyPrefix($prefix);
		$storage->setIndexKey($prefix . 'index');
		$storage->setMode(RedisStorage::MODE_TOKEN);
		try {
			$redis = $storage->getRedis();
		} catch (\Throwable $e) {
			Backends::requireBackend($this, false, 'No reachable Redis: ' . $e->getMessage());
		}
		$keys = [];
		try {
			foreach (json_decode((string) file_get_contents(self::directory('v0.2.0') . '/redis.json'), true, 512, JSON_THROW_ON_ERROR) as $key => [$type, $value]) {
				$keys[] = $key = str_starts_with($key, 'fixture:') ? $prefix . substr($key, 8) : $prefix . 'index';
				match ($type) {
					'string' => $redis->set($key, $value),
					'set' => $redis->sAdd($key, ...$value),
					'hash' => $redis->hMSet($key, array_column($value, 1, 0)),
				};
			}
			$loaded = 0;
			foreach (self::expected('v0.2.0')['models'] as $name => $model) {
				if ($storage->exists($name)) {
					$this->assertScores($model, $storage, $name, self::EXACT);
					$loaded++;
				}
			}
			self::assertSame(8, $loaded);
		} finally {
			$redis->del($keys);
		}
	}

	public function testATaggerKeepsItsCalibration(): void
	{
		$storage = new FileStorage();
		$storage->setDirectory(self::directory('v0.2.0') . '/payload');
		$tagger = new Tagger();
		$tagger->getClassifier()->setStorage($storage);
		$tagger->getClassifier()->load('tagger');
		self::assertTrue($tagger->getIsCalibrated());
		$expected = self::expected('v0.2.0')['tagger'];
		self::assertNotEmpty($expected);
		foreach ($expected['documents'] ?? $expected as $document) {
			$actual = $tagger->probabilities($document['document']);
			foreach ($document['probabilities'] as $label => $probability) {
				[$label, $probability] = is_array($probability) ? $probability : [$label, $probability];
				self::assertEqualsWithDelta((float) $probability, $actual[$label], self::EXACT, (string) $label);
			}
		}
	}
}
