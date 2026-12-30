<?php

namespace Belisoful\Bayesian\Test\Unit\Storage;

use Belisoful\Bayesian\Classifier\BernoulliNaiveBayes;
use Belisoful\Bayesian\Classifier\ComplementNaiveBayes;
use Belisoful\Bayesian\Classifier\NaiveBayesClassifier;
use Belisoful\Bayesian\Storage\Sql\PdoConnection;
use Belisoful\Bayesian\Storage\SqlStorage;
use Belisoful\Bayesian\Test\Support\Backends;
use Belisoful\Bayesian\Tokenizer\WordTokenizer;
use PHPUnit\Framework\TestCase;

/**
 * Covers several models living in one storage backend.
 *
 * The interesting cases are the ones where models could bleed into each other: overlapping
 * vocabularies, opposite labels, incremental training on one while another is loaded. A model is
 * identified only by its name, so isolation is a property of the storage keying rather than of
 * anything the classifier does, and it is worth pinning down explicitly.
 */
class MultiModelTest extends TestCase
{
	/** @var string[] Files to remove after the test. */
	private array $files = [];

	protected function setUp(): void
	{
		Backends::requireBackend($this, extension_loaded('pdo'), 'pdo extension not available');
		Backends::requireBackend(
			$this,
			in_array('sqlite', \PDO::getAvailableDrivers(), true),
			'pdo_sqlite driver not available'
		);
	}

	protected function tearDown(): void
	{
		foreach ($this->files as $file) {
			@unlink($file);
		}
		$this->files = [];
	}

	private function file(): string
	{
		$file = sys_get_temp_dir() . '/bayesian-multi-' . uniqid('', true) . '.sqlite';
		$this->files[] = $file;
		return $file;
	}

	private function storage(string $file, string $mode): SqlStorage
	{
		$storage = new SqlStorage(new PdoConnection('sqlite:' . $file));
		$storage->setMode($mode);
		return $storage;
	}

	/** @return string[] Both storage layouts; multi-model behaviour must not differ between them. */
	public static function modes(): array
	{
		return [SqlStorage::MODE_PAYLOAD, SqlStorage::MODE_TOKEN];
	}

	public function testOneBackendHoldsSeveralModelsOfDifferentVariantsAndTokenizers()
	{
		foreach (self::modes() as $mode) {
			$storage = $this->storage($this->file(), $mode);

			$spam = new NaiveBayesClassifier();
			$spam->setStorage($storage);
			$spam->setName('comment-spam');
			$spam->trainOne('spam', 'cheap pills buy watches');
			$spam->trainOne('ham', 'project meeting agenda');
			$spam->save();

			$language = new BernoulliNaiveBayes();
			$language->setStorage($storage);
			$language->setName('language-id');
			$language->trainOne('en', 'the quick brown fox');
			$language->trainOne('fr', 'le renard brun rapide');
			$language->save();

			$topic = new ComplementNaiveBayes();
			$topic->setStorage($storage);
			$topic->setName('topic');
			$topic->trainOne('tech', 'database index query optimizer');
			$topic->trainOne('sport', 'match goal referee season');
			$topic->save();

			self::assertSame(['comment-spam', 'language-id', 'topic'], $storage->list(), $mode);

			$loadedSpam = new NaiveBayesClassifier();
			$loadedSpam->setStorage($storage);
			$loadedSpam->load('comment-spam');
			$loadedLanguage = new BernoulliNaiveBayes();
			$loadedLanguage->setStorage($storage);
			$loadedLanguage->load('language-id');
			$loadedTopic = new ComplementNaiveBayes();
			$loadedTopic->setStorage($storage);
			$loadedTopic->load('topic');

			self::assertSame('spam', $loadedSpam->classify('cheap watches'), $mode);
			self::assertSame('fr', $loadedLanguage->classify('le renard'), $mode);
			self::assertSame('tech', $loadedTopic->classify('query optimizer'), $mode);
			self::assertSame(['spam', 'ham'], $loadedSpam->getVocabulary()->getCategoryNames(), $mode);
			self::assertSame(['en', 'fr'], $loadedLanguage->getVocabulary()->getCategoryNames(), $mode);
		}
	}

	public function testModelsWithFullyOverlappingVocabulariesStayIsolated()
	{
		// Two models over the same tokens with opposite labels: if the storage keyed anything
		// by token alone, these would contaminate each other and both would be wrong.
		foreach (self::modes() as $mode) {
			$storage = $this->storage($this->file(), $mode);

			$a = new NaiveBayesClassifier();
			$a->setStorage($storage);
			$a->setName('A');
			$a->trainOne('yes', 'alpha beta gamma');
			$a->trainOne('no', 'delta epsilon');
			$a->save();

			$b = new NaiveBayesClassifier();
			$b->setStorage($storage);
			$b->setName('B');
			$b->trainOne('no', 'alpha beta gamma');
			$b->trainOne('yes', 'delta epsilon');
			$b->save();

			$soloStorage = $this->storage($this->file(), $mode);
			$solo = new NaiveBayesClassifier();
			$solo->setStorage($soloStorage);
			$solo->setName('A');
			$solo->trainOne('yes', 'alpha beta gamma');
			$solo->trainOne('no', 'delta epsilon');
			$solo->save();

			$loadedA = new NaiveBayesClassifier();
			$loadedA->setStorage($storage);
			$loadedA->load('A');
			$loadedB = new NaiveBayesClassifier();
			$loadedB->setStorage($storage);
			$loadedB->load('B');
			$loadedSolo = new NaiveBayesClassifier();
			$loadedSolo->setStorage($soloStorage);
			$loadedSolo->load('A');

			self::assertSame('yes', $loadedA->classify('alpha'), $mode);
			self::assertSame('no', $loadedB->classify('alpha'), $mode);
			// Sharing a backend must not change a model's numbers at all.
			self::assertSame($loadedSolo->score('alpha beta'), $loadedA->score('alpha beta'), $mode);
			self::assertSame(2, $loadedA->getVocabulary()->getTotalDocuments(), $mode);
			self::assertSame(
				$loadedSolo->getVocabulary()->getVocabularySize(),
				$loadedA->getVocabulary()->getVocabularySize(),
				$mode
			);
		}
	}

	public function testTrainingOneModelLeavesItsNeighbourUntouched()
	{
		$storage = $this->storage($this->file(), SqlStorage::MODE_TOKEN);
		foreach (['A', 'B'] as $name) {
			$c = new NaiveBayesClassifier();
			$c->setStorage($storage);
			$c->setName($name);
			$c->trainOne('yes', 'alpha beta');
			$c->trainOne('no', 'gamma delta');
			$c->save();
		}
		$writer = new NaiveBayesClassifier();
		$writer->setStorage($storage);
		$writer->load('B');
		$writer->trainOne('no', 'alpha alpha alpha epsilon');

		$reader = new NaiveBayesClassifier();
		$reader->setStorage($storage);
		$reader->load('A');
		self::assertSame(2, $reader->getVocabulary()->getTotalDocuments());
		self::assertSame(4, $reader->getVocabulary()->getVocabularySize());

		$readerB = new NaiveBayesClassifier();
		$readerB->setStorage($storage);
		$readerB->load('B');
		self::assertSame(3, $readerB->getVocabulary()->getTotalDocuments());
		self::assertSame(5, $readerB->getVocabulary()->getVocabularySize());
	}

	public function testTokenizerSettingsTravelPerModel()
	{
		foreach (self::modes() as $mode) {
			$storage = $this->storage($this->file(), $mode);
			$tokenizer = new WordTokenizer();
			$tokenizer->setMinLength(7);
			$tokenizer->setStopWords(['ignoreme']);

			$c = new NaiveBayesClassifier();
			$c->setStorage($storage);
			$c->setName('C');
			$c->setTokenizer($tokenizer);
			$c->trainOne('x', 'enormous ignoreme tiny');
			$c->trainOne('y', 'gigantic minuscule');
			$c->save();

			$loaded = new NaiveBayesClassifier();
			$loaded->setStorage($storage);
			$loaded->load('C');
			self::assertSame(7, $loaded->getTokenizer()->getMinLength(), $mode);
			self::assertSame(['ignoreme'], $loaded->getTokenizer()->getStopWords(), $mode);
		}
	}
}
