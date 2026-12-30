<?php

namespace Belisoful\Bayesian\Test\Unit\Storage;

use Belisoful\Bayesian\Classifier\BernoulliNaiveBayes;
use Belisoful\Bayesian\Classifier\ComplementNaiveBayes;
use Belisoful\Bayesian\Classifier\NaiveBayesClassifier;
use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\Recommender;
use Belisoful\Bayesian\Storage\MemoryStorage;
use Belisoful\Bayesian\Storage\RedisStorage;
use Belisoful\Bayesian\Storage\SqlStorage;
use Belisoful\Bayesian\Tagger;
use Belisoful\Bayesian\Test\Support\Backends;
use Belisoful\Bayesian\Tokenizer\NGramTokenizer;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;

/**
 * What every per-token storage does alike: a model kept in one scores, trains and forgets
 * exactly as the same model does in memory.
 */
class TokenStorageContractTest extends TestCase
{
	/** @var array<int, RedisStorage|SqlStorage> */
	private array $storages = [];

	/** @var string[] */
	private array $files = [];

	protected function tearDown(): void
	{
		foreach ($this->storages as $storage) {
			if ($storage instanceof SqlStorage) {
				Backends::dropTables($storage);
			} else {
				foreach ($storage->getRedis()->keys($storage->getKeyPrefix() . '*') ?: [] as $key) {
					$storage->getRedis()->del($key);
				}
			}
		}
		foreach ($this->files as $file) {
			@unlink($file);
		}
		$this->storages = $this->files = [];
	}

	/** @return array<string, array{0: string}> */
	public static function backends(): array
	{
		return ['sqlite' => ['sqlite'], 'mysql' => ['mysql'], 'pgsql' => ['pgsql'], 'redis' => ['redis']];
	}

	/** @return array<string, array{0: string, 1: class-string<NaiveBayesClassifier>}> */
	public static function classifiers(): array
	{
		$sets = [];
		foreach (array_keys(self::backends()) as $backend) {
			foreach ([NaiveBayesClassifier::class, BernoulliNaiveBayes::class, ComplementNaiveBayes::class] as $class) {
				$sets[$backend . ' ' . basename(strtr($class, '\\', '/'))] = [$backend, $class];
			}
		}
		return $sets;
	}

	private function storage(string $backend): RedisStorage|SqlStorage
	{
		$id = str_replace('.', '', uniqid('', true));
		if ($backend === 'redis') {
			Backends::requireBackend($this, extension_loaded('redis'), 'redis extension not available');
			$storage = Backends::open(['backend' => 'redis', 'prefix' => "contract{$id}:", 'index' => "contract{$id}:index"]);
			$storage->setTimeout(0.5);
			try {
				$storage->getRedis();
			} catch (\Throwable $e) {
				Backends::requireBackend($this, false, 'No reachable Redis: ' . $e->getMessage());
			}
		} else {
			$this->files[] = $file = sys_get_temp_dir() . "/bayesian-contract-{$id}.sqlite";
			$storage = Backends::open(['backend' => 'sql', 'table' => 'bayes_k' . $id] + Backends::describe($this, $backend, $file));
		}
		$this->storages[] = $storage;
		return $storage;
	}

	/** @param class-string<NaiveBayesClassifier> $class */
	private function stored(RedisStorage|SqlStorage $storage, NaiveBayesClassifier $source, string $class = NaiveBayesClassifier::class, string $name = 'm'): NaiveBayesClassifier
	{
		$memory = new MemoryStorage();
		$source->setStorage($memory);
		$source->setName('m');
		$source->save();
		$copy = new $class();
		$copy->setStorage($memory);
		$copy->load('m');
		$copy->setStorage($storage);
		$copy->setName($name);
		$copy->save();
		$copy->load($name);
		return $copy;
	}

	private function assertSameModel(NaiveBayesClassifier $expected, NaiveBayesClassifier $actual, string $document, string $message = ''): void
	{
		$actual->getVocabulary()->refresh();
		self::assertSame($expected->getVocabulary()->getVocabularySize(), $actual->getVocabulary()->getVocabularySize(), $message);
		self::assertSame($expected->getVocabulary()->getTotalDocuments(), $actual->getVocabulary()->getTotalDocuments(), $message);
		self::assertEqualsWithDelta($expected->score($document), $actual->score($document), 1e-12, $message);
	}

	/** @param class-string<NaiveBayesClassifier> $class */
	#[DataProvider('classifiers')]
	public function testAnyOrderOfTrainingAndWithdrawingMatchesTheModelInMemory(string $backend, string $class): void
	{
		mt_srand(7);
		$memory = new $class();
		foreach (['spam', 'ham', 'other'] as $category) {
			// Enough that no category runs out of documents: one emptied by withdrawing others
			// than it was trained on is left with words, and no two kinds of model agree on them.
			for ($i = 0; $i < 30; $i++) {
				$memory->trainOne($category, 'w1 w2 w3 ' . $category);
			}
		}
		$stored = $this->stored($this->storage($backend), $memory, $class);
		for ($i = 0; $i < 60; $i++) {
			$document = implode(' ', array_map(static fn () => 'w' . mt_rand(1, 12), range(1, mt_rand(1, 6))));
			$category = ['spam', 'ham', 'other'][mt_rand(0, 2)];
			// A document that was never trained too: there is less to take away than it asks for.
			$operation = mt_rand(0, 9) < 6 ? 'trainOne' : 'untrainOne';
			$memory->$operation($category, $document);
			$stored->$operation($category, $document);
			$this->assertSameModel($memory, $stored, $document, "step {$i}: {$operation} {$category} '{$document}'");
		}
	}

	#[DataProvider('backends')]
	public function testWithdrawingUnknownWordsTakesNothingFromTheTotals(string $backend): void
	{
		$memory = new NaiveBayesClassifier();
		foreach (['cheap pills buy now', 'cheap watches', 'lunch offer cheap'] as $document) {
			$memory->trainOne('spam', $document);
		}
		$memory->trainOne('ham', 'lunch meeting');
		$storage = $this->storage($backend);
		$stored = $this->stored($storage, $memory);
		foreach ([$memory, $stored] as $classifier) {
			$classifier->untrainOne('spam', 'never seen any of these words before');
		}
		self::assertSame(9, $storage->loadTokenCategories('m')['spam']['totalTokens']);
		$this->assertSameModel($memory, $stored, 'lunch meeting');
	}

	#[DataProvider('backends')]
	public function testAWithdrawnWordLeavesNothingBehind(string $backend): void
	{
		$storage = $this->storage($backend);
		$classifier = new NaiveBayesClassifier();
		$classifier->trainOne('spam', 'cheap');
		$classifier->trainOne('ham', 'lunch');
		$stored = $this->stored($storage, $classifier);
		$stored->trainOne('spam', 'secret');
		$stored->untrainOne('spam', 'secret');
		self::assertSame([], $storage->loadTokens('m', ['secret']));
		self::assertSame(2, $storage->loadTokenMeta('m')['vocabularySize']);
		if ($storage instanceof SqlStorage) {
			foreach (['_tokens', '_vocab'] as $suffix) {
				$rows = $storage->getConnection()->query("SELECT token FROM {$storage->getTable()}{$suffix} WHERE model = :m", [':m' => 'm']);
				self::assertEqualsCanonicalizing(['cheap', 'lunch'], array_column($rows, 'token'));
			}
		} else {
			self::assertSame(0, $storage->getRedis()->exists($storage->getKeyPrefix() . 'm:__t:secret'));
		}
	}

	#[DataProvider('backends')]
	public function testKeysAreComparedExactly(string $backend): void
	{
		$long = str_repeat('x', 300);
		$words = ['resume', 'résumé', 'RESUME', 'a', 'a ', "nul\0one", 'nul', '0', '00', $long,
			// The key a SQL storage makes of the long word, itself a word.
			str_repeat('x', 150) . '~' . sha1($long)];
		$memory = new NaiveBayesClassifier();
		foreach (['Spam', 'spam', 'spam ', '7'] as $i => $category) {
			$memory->trainOne($category, array_merge(...array_map(static fn (string $word, int $j) => array_fill(0, 1 + ($i + $j) % 4, $word), $words, array_keys($words))));
		}
		$storage = $this->storage($backend);
		$stored = $this->stored($storage, $memory);
		foreach ($words as $word) {
			self::assertEqualsWithDelta($memory->score([$word]), $stored->score([$word]), 1e-12, json_encode($word) ?: '');
		}
		foreach ([$memory, $stored] as $classifier) {
			$classifier->trainOne('spam', $words);
		}
		self::assertSame(count($words), $storage->loadTokenMeta('m')['vocabularySize']);
		foreach ($words as $word) {
			self::assertEqualsWithDelta($memory->score([$word]), $stored->score([$word]), 1e-12, json_encode($word) ?: '');
		}
	}

	#[DataProvider('backends')]
	public function testATextWithNullBytesCanBeTrainedAndClassified(string $backend): void
	{
		$memory = new NaiveBayesClassifier();
		$memory->setTokenizer(new NGramTokenizer());
		$memory->trainOne('spam', "a\0ba\0c");
		$memory->trainOne('ham', 'abcdef');
		$stored = $this->stored($this->storage($backend), $memory);
		foreach ([$memory, $stored] as $classifier) {
			$classifier->trainOne('spam', "x\0y");
		}
		$this->assertSameModel($memory, $stored, "a\0b");
	}

	#[DataProvider('backends')]
	public function testModelNamesAreExactAndListedInByteOrder(string $backend): void
	{
		$storage = $this->storage($backend);
		$names = ['10', '9', 'Alice', 'alice', 'b', 'Élise', 'Zoe'];
		foreach (array_reverse($names) as $i => $name) {
			$classifier = new NaiveBayesClassifier();
			$classifier->setStorage($storage);
			$classifier->setName($name);
			$classifier->trainOne('c' . $i, 'word');
			$classifier->save();
		}
		self::assertSame(['10', '9', 'Alice', 'Zoe', 'alice', 'b', 'Élise'], $storage->list());
		$storage->delete('Alice');
		self::assertTrue($storage->exists('alice'));
		self::assertSame(['c3'], array_keys($storage->loadTokenCategories('alice')));
	}

	#[DataProvider('backends')]
	public function testATaggerCountsADocumentInAllItsLabelsOrInNone(string $backend): void
	{
		$storage = $this->storage($backend);
		$memory = new Tagger();
		$memory->train(['php'], 'elephant code');
		$memory->train(['sql', 'code'], 'select code');
		$tagger = new Tagger();
		$tagger->getClassifier()->setStorage($storage);
		$tagger->getClassifier()->setName('t');
		$tagger->train(['php'], 'elephant code');
		$tagger->train(['sql', 'code'], 'select code');
		$tagger->getClassifier()->save();
		$tagger->getClassifier()->load('t');
		foreach ([$memory, $tagger] as $each) {
			$each->train(['sql', 'new'], 'select join');
			$each->untrain(['php'], 'elephant code');
		}
		self::assertEqualsWithDelta($memory->probabilities('select code join'), $tagger->probabilities('select code join'), 1e-12);
		self::assertSame(1, $storage->loadTokenCategories('t')['new']['documentCount']);
	}

	#[DataProvider('backends')]
	public function testTrainingDoesNotTakeBackTheSettingsOfAnother(string $backend): void
	{
		$storage = $this->storage($backend);
		$source = new NaiveBayesClassifier();
		$source->trainOne('spam', 'cheap');
		$source->trainOne('ham', 'lunch');
		$first = $this->stored($storage, $source);
		$second = new NaiveBayesClassifier();
		$second->setStorage($storage);
		$second->load('m');
		$second->setAlpha(0.5);
		$second->save();
		$first->trainOne('new', 'cheap lunch');
		$meta = $storage->loadTokenMeta('m');
		self::assertEquals(0.5, $meta['alpha']);
		self::assertSame(['spam', 'ham', 'new'], $meta['categoryOrder']);
		self::assertSame(3, $meta['totalDocuments']);
		self::assertFalse($storage->saveTokenMeta('missing', $meta));
		self::assertFalse($storage->exists('missing'));
	}

	#[DataProvider('backends')]
	public function testDeletingRemovesEverything(string $backend): void
	{
		$storage = $this->storage($backend);
		$source = new ComplementNaiveBayes();
		$source->trainOne('spam', 'cheap');
		$source->trainOne('ham', 'lunch');
		$this->stored($storage, $source, ComplementNaiveBayes::class)->trainOne('spam', 'more');
		$storage->delete('m');
		self::assertFalse($storage->exists('m'));
		self::assertSame([], $storage->loadTokenCategories('m'));
		self::assertSame([], $storage->loadTokens('m', ['cheap', 'lunch', 'more']));
		if ($storage instanceof RedisStorage) {
			self::assertSame([], $storage->getRedis()->keys($storage->getKeyPrefix() . '*'));
		}
	}

	/** @return array<string, array{0: string}> */
	public static function databases(): array
	{
		return ['sqlite' => ['sqlite'], 'mysql' => ['mysql'], 'pgsql' => ['pgsql']];
	}

	#[DataProvider('databases')]
	public function testNamesTheColumnsCannotHoldAreRefused(string $driver): void
	{
		$storage = $this->storage($driver);
		$names = ["a\0b", "a\xffb"];
		if ($driver !== 'sqlite') {
			$names[] = str_repeat('n', 192);
		}
		foreach ($names as $name) {
			foreach ([fn () => $storage->loadTokenMeta($name), fn () => $storage->delete($name), fn () => $storage->exists($name), fn () => $storage->save($name, [])] as $call) {
				try {
					$call();
					self::fail('expected exception');
				} catch (InvalidValueException $e) {
					self::assertSame('bayesian_storage_name_invalid', $e->getErrorCode());
				}
			}
			try {
				$storage->applyDeltas('m', $name, ['a' => ['count' => 1, 'docCount' => 1]], [], ['documentCount' => 1, 'totalTokens' => 1]);
				self::fail('expected exception');
			} catch (InvalidValueException $e) {
				self::assertSame('bayesian_category_invalid', $e->getErrorCode());
			}
		}
	}

	/** @return array<string, array{0: string, 1: string}> The character sets of the tables and of the connection. */
	public static function charsets(): array
	{
		return [
			'utf8mb4 tables, utf8mb4 connection' => ['utf8mb4', 'utf8mb4'],
			'utf8mb4 tables, latin1 connection' => ['utf8mb4', 'latin1'],
			'latin1 tables, utf8mb4 connection' => ['latin1', 'utf8mb4'],
			'latin1 tables, latin1 connection' => ['latin1', 'latin1'],
		];
	}

	#[DataProvider('charsets')]
	public function testTheUpgradeStatementsMakeAnOlderMySqlTableExact(string $tables, string $connected): void
	{
		$database = Backends::describe($this, 'mysql', '');
		$database['dsn'] .= ';charset=' . $connected;
		$connection = Backends::connect($database);
		$storage = new SqlStorage($connection);
		$storage->setTable('bayes_k' . str_replace('.', '', uniqid('', true)));
		$storage->setMode(SqlStorage::MODE_TOKEN);
		$storage->setAutoCreateTable(false);
		$this->storages[] = $storage;
		foreach (array_merge([$storage->getCreateTableSql('mysql')], $storage->getCreateTokenTableSql('mysql')) as $sql) {
			$connection->execute(str_replace('VARBINARY(764)', 'VARCHAR(191)', $sql) . ' DEFAULT CHARSET=' . $tables);
		}
		$source = new ComplementNaiveBayes();
		$source->trainOne('café', 'naïve crème');
		$source->trainOne('thé', 'été resume');
		$name = 'Élise';
		$stored = $this->stored($storage, $source, ComplementNaiveBayes::class, $name);
		foreach ([$source, $stored] as $classifier) {
			$classifier->trainOne('café', 'crème brulée');
		}
		$this->assertSameModel($source, $stored, 'crème été', 'before the upgrade');
		foreach ($storage->getUpgradeTableSql('mysql', true, $connected) as $sql) {
			$connection->execute($sql);
		}
		$stored = new ComplementNaiveBayes();
		$stored->setStorage($storage);
		$stored->load($name);
		$this->assertSameModel($source, $stored, 'crème été resume', 'every row is kept');
		foreach ([$source, $stored] as $classifier) {
			$classifier->trainOne('thé', 'résumé');
		}
		$this->assertSameModel($source, $stored, 'resume résumé');
	}

	public function testTheUpgradeKeepsKeysTheTableHeldApart(): void
	{
		$storage = $this->storage('mysql');
		$storage->setAutoCreateTable(false);
		$connection = $storage->getConnection();
		foreach (array_merge([$storage->getCreateTableSql('mysql')], $storage->getCreateTokenTableSql('mysql')) as $sql) {
			$connection->execute(str_replace('VARBINARY(764)', 'VARCHAR(191)', $sql) . ' DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin');
		}
		$source = new NaiveBayesClassifier();
		$source->trainOne('en', 'resume');
		$source->trainOne('fr', 'résumé');
		$stored = $this->stored($storage, $source);
		foreach ($storage->getUpgradeTableSql('mysql', true) as $sql) {
			$connection->execute($sql);
		}
		$this->assertSameModel($source, $stored, 'resume');
		foreach ($storage->getUpgradeTableSql('mysql', true) as $sql) {
			$connection->execute($sql);
		}
		$this->assertSameModel($source, $stored, 'résumé', 'running it again changes nothing');
	}

	public function testTheUpgradeStatementsNameWhatTheyChange(): void
	{
		$storage = new SqlStorage();
		self::assertSame([], $storage->getUpgradeTableSql('pgsql', true));
		self::assertCount(2, $storage->getUpgradeTableSql('mysql'));
		self::assertStringContainsString('CHARACTER SET latin1', $storage->getUpgradeTableSql('mysql', false, 'latin1')[0]);
		foreach (['', "utf8\n", 'utf8; DROP TABLE x'] as $charset) {
			try {
				$storage->getUpgradeTableSql('mysql', true, $charset);
				self::fail('expected exception');
			} catch (InvalidValueException $e) {
				self::assertSame('bayesian_storage_charset_invalid', $e->getErrorCode());
			}
		}
	}

	/** @param class-string<NaiveBayesClassifier> $class */
	#[DataProvider('classifiers')]
	public function testRecommendationsMatchTheModelInMemory(string $backend, string $class): void
	{
		$memory = new $class();
		foreach (['liked' => 'red shoes 131072', 'ignored' => 'blue hat 262144 red'] as $category => $document) {
			$memory->trainOne($category, $document);
		}
		$stored = $this->stored($this->storage($backend), $memory, $class);
		$context = ['red unknown 131072 393216', '524288 red'];
		$candidates = ['blue', 'red', 'shoes new', '262144', 'nothing'];
		$expected = [];
		foreach ($candidates as $candidate) {
			$expected[$candidate] = $memory->score(implode(' ', $context) . ' ' . $candidate)['liked'];
		}
		arsort($expected);
		foreach ([$memory, $stored] as $classifier) {
			$recommender = new Recommender();
			$recommender->setClassifier($classifier);
			self::assertEqualsWithDelta($expected, $recommender->recommend($context, $candidates), 1e-12);
		}
	}
}
