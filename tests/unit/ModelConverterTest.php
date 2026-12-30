<?php

namespace Belisoful\Bayesian\Test\Unit;

use Belisoful\Bayesian\Classifier\BernoulliNaiveBayes;
use Belisoful\Bayesian\Classifier\ComplementNaiveBayes;
use Belisoful\Bayesian\Classifier\NaiveBayesClassifier;
use Belisoful\Bayesian\Exception\ConfigurationException;
use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\ModelConverter;
use Belisoful\Bayesian\Storage\MemoryStorage;
use Belisoful\Bayesian\Storage\Sql\PdoConnection;
use Belisoful\Bayesian\Storage\SqlStorage;
use Belisoful\Bayesian\Test\Support\Backends;
use Belisoful\Bayesian\Tokenizer\NGramTokenizer;
use PHPUnit\Framework\TestCase;

/**
 * Covers the whole-payload to per-token converter.
 *
 * A conversion changes only the layout, never the model, so the assertions compare the
 * converted model's scores against the source's — a difference of anything but zero is a bug in
 * the conversion, not a tolerance to accept.
 */
class ModelConverterTest extends TestCase
{
	/** @var string[] Files and directories to remove after the test. */
	private array $paths = [];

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
		foreach ($this->paths as $path) {
			if (is_dir($path)) {
				array_map('unlink', glob($path . '/*') ?: []);
				@rmdir($path);
			} else {
				@unlink($path);
			}
		}
		$this->paths = [];
	}

	private function sqlFile(): string
	{
		$file = sys_get_temp_dir() . '/bayesian-convert-' . uniqid('', true) . '.sqlite';
		$this->paths[] = $file;
		return $file;
	}

	private function tokenStorage(string $file): SqlStorage
	{
		$storage = new SqlStorage(new PdoConnection('sqlite:' . $file));
		$storage->setMode(SqlStorage::MODE_TOKEN);
		return $storage;
	}

	private function payloadStorage(string $file): SqlStorage
	{
		$storage = new SqlStorage(new PdoConnection('sqlite:' . $file));
		return $storage;
	}

	private function train(NaiveBayesClassifier $classifier): NaiveBayesClassifier
	{
		$corpus = [
			['spam', 'cheap pills buy now cheap watches'],
			['spam', 'lowest prices order now limited offer'],
			['ham', 'project meeting agenda tomorrow morning'],
			['ham', 'please review the quarterly report'],
		];
		foreach ($corpus as [$category, $document]) {
			$classifier->trainOne($category, $document);
		}
		return $classifier;
	}

	public function testConvertPreservesScoresForEveryVariant()
	{
		foreach ([NaiveBayesClassifier::class, BernoulliNaiveBayes::class, ComplementNaiveBayes::class] as $class) {
			$srcFile = $this->sqlFile();
			$destFile = $this->sqlFile();

			$source = $this->payloadStorage($srcFile);
			$original = new $class();
			$original->setStorage($source);
			$original->setName('m');
			$original->setAlpha(0.5);
			$this->train($original)->save();

			$destination = $this->tokenStorage($destFile);
			(new ModelConverter())->convert($source, $destination, 'm');

			$converted = new $class();
			$converted->setStorage($destination);
			$converted->load('m');

			self::assertFalse($converted->getVocabulary()->getSupportsFullScan(), $class);
			foreach (['cheap prices now', 'review the report', 'free'] as $probe) {
				self::assertSame($original->score($probe), $converted->score($probe), $class . ' / ' . $probe);
			}
		}
	}

	public function testConvertPicksTheVariantFromTheStoredKind()
	{
		// The caller does not name the variant; the converter reads it from the payload. A
		// Complement model must come back as Complement, not the base classifier.
		$srcFile = $this->sqlFile();
		$destFile = $this->sqlFile();
		$source = $this->payloadStorage($srcFile);
		$original = new ComplementNaiveBayes();
		$original->setStorage($source);
		$original->setName('m');
		$this->train($original)->save();

		(new ModelConverter())->convert($source, $this->tokenStorage($destFile), 'm');

		// Loading the converted model as the WRONG variant must be refused by the kind marker,
		// proving the marker survived the conversion.
		$wrong = new BernoulliNaiveBayes();
		$wrong->setStorage($this->tokenStorage($destFile));
		$this->expectException(InvalidValueException::class);
		$wrong->load('m');
	}

	public function testConvertCarriesTheTokenizerAndSettings()
	{
		$srcFile = $this->sqlFile();
		$destFile = $this->sqlFile();
		$tokenizer = new NGramTokenizer();
		$tokenizer->setN(3);
		$tokenizer->setCharacters(true);

		$source = $this->payloadStorage($srcFile);
		$original = new NaiveBayesClassifier();
		$original->setStorage($source);
		$original->setName('m');
		$original->setTokenizer($tokenizer);
		$original->setUseTfidf(true);
		$this->train($original)->save();

		(new ModelConverter())->convert($source, $this->tokenStorage($destFile), 'm');

		$converted = new NaiveBayesClassifier();
		$converted->setStorage($this->tokenStorage($destFile));
		$converted->load('m');
		self::assertInstanceOf(NGramTokenizer::class, $converted->getTokenizer());
		self::assertSame(3, $converted->getTokenizer()->getN());
		self::assertTrue($converted->getUseTfidf());
	}

	public function testConvertAcrossBackends()
	{
		// The source need not be SQL; a file or in-process blob converts just as well.
		$memory = new MemoryStorage();
		$original = new NaiveBayesClassifier();
		$original->setStorage($memory);
		$original->setName('m');
		$this->train($original)->save();

		$destFile = $this->sqlFile();
		(new ModelConverter())->convert($memory, $this->tokenStorage($destFile), 'm');

		$converted = new NaiveBayesClassifier();
		$converted->setStorage($this->tokenStorage($destFile));
		$converted->load('m');
		self::assertSame($original->score('cheap review'), $converted->score('cheap review'));
	}

	public function testConvertToANewName()
	{
		$srcFile = $this->sqlFile();
		$destFile = $this->sqlFile();
		$source = $this->payloadStorage($srcFile);
		$original = new NaiveBayesClassifier();
		$original->setStorage($source);
		$original->setName('original');
		$this->train($original)->save();

		$destination = $this->tokenStorage($destFile);
		(new ModelConverter())->convert($source, $destination, 'original', 'renamed');
		self::assertSame(['renamed'], $destination->list());
	}

	public function testConvertInPlaceIntoTheSameDatabase()
	{
		// The common case: promote a blob model to per-token within one database, by pointing a
		// payload-mode and a token-mode storage at the same connection string.
		$file = $this->sqlFile();
		$source = $this->payloadStorage($file);
		$original = new ComplementNaiveBayes();
		$original->setStorage($source);
		$original->setName('m');
		$this->train($original)->save();

		$destination = $this->tokenStorage($file);
		(new ModelConverter())->convert($source, $destination, 'm');

		$converted = new ComplementNaiveBayes();
		$converted->setStorage($this->tokenStorage($file));
		$converted->load('m');
		self::assertFalse($converted->getVocabulary()->getSupportsFullScan());
		self::assertSame($original->score('cheap prices'), $converted->score('cheap prices'));
	}

	public function testConvertAllConvertsEveryModel()
	{
		$srcFile = $this->sqlFile();
		$destFile = $this->sqlFile();
		$source = $this->payloadStorage($srcFile);
		foreach (['alpha', 'beta', 'gamma'] as $name) {
			$c = new NaiveBayesClassifier();
			$c->setStorage($source);
			$c->setName($name);
			$this->train($c)->save();
		}

		$destination = $this->tokenStorage($destFile);
		$converted = (new ModelConverter())->convertAll($source, $destination);
		sort($converted);
		self::assertSame(['alpha', 'beta', 'gamma'], $converted);
		self::assertSame(['alpha', 'beta', 'gamma'], $destination->list());
	}

	public function testConvertRejectsAPayloadDestination()
	{
		$srcFile = $this->sqlFile();
		$source = $this->payloadStorage($srcFile);
		$original = new NaiveBayesClassifier();
		$original->setStorage($source);
		$original->setName('m');
		$this->train($original)->save();

		$payloadDest = $this->payloadStorage($this->sqlFile());
		try {
			(new ModelConverter())->convert($source, $payloadDest, 'm');
			self::fail('expected a payload destination to be rejected');
		} catch (InvalidValueException $e) {
			self::assertSame('bayesian_convert_destination_not_token', $e->getErrorCode());
		}
	}

	public function testConvertRejectsAnAlreadyPerTokenSource()
	{
		$file = $this->sqlFile();
		$tokenSource = $this->tokenStorage($file);
		$original = new NaiveBayesClassifier();
		$original->setStorage($tokenSource);
		$original->setName('m');
		$this->train($original)->save();

		// Reading it back through a payload-mode storage on the same DB yields the meta blob,
		// which carries tokenMode=true; the converter must refuse it.
		$payloadView = $this->payloadStorage($file);
		try {
			(new ModelConverter())->convert($payloadView, $this->tokenStorage($this->sqlFile()), 'm');
			self::fail('expected an already-per-token source to be rejected');
		} catch (InvalidValueException $e) {
			self::assertSame('bayesian_convert_source_already_token', $e->getErrorCode());
		}
	}

	public function testConvertRejectsAMissingModel()
	{
		$source = $this->payloadStorage($this->sqlFile());
		$this->expectException(ConfigurationException::class);
		(new ModelConverter())->convert($source, $this->tokenStorage($this->sqlFile()), 'nope');
	}

	public function testConvertRejectsAnUnknownKind()
	{
		// A payload whose kind names a variant the converter has no class for.
		$source = new MemoryStorage();
		$source->save('m', ['kind' => 'quantum-naive-bayes', 'categories' => [], 'documentFrequency' => [], 'totalDocuments' => 0]);
		try {
			(new ModelConverter())->convert($source, $this->tokenStorage($this->sqlFile()), 'm');
			self::fail('expected an unknown kind to be rejected');
		} catch (InvalidValueException $e) {
			self::assertSame('bayesian_convert_kind_unknown', $e->getErrorCode());
		}
	}

	public function testRegisterKindRejectsANonClassifier()
	{
		$converter = new ModelConverter();
		$this->expectException(InvalidValueException::class);
		$converter->registerKind('bogus', \stdClass::class);
	}

	public function testAModelIsPromotedWithinOneTableOverOneConnection()
	{
		$connection = new PdoConnection('sqlite::memory:');
		$payload = new SqlStorage($connection);
		$token = new SqlStorage($connection);
		$token->setMode(SqlStorage::MODE_TOKEN);
		$source = $this->train(new NaiveBayesClassifier());
		$source->setStorage($payload);
		$source->setName('m');
		$source->save();
		(new ModelConverter())->convert($payload, $token, 'm');
		$loaded = new NaiveBayesClassifier();
		$loaded->setStorage($token);
		$loaded->load('m');
		self::assertFalse($loaded->getVocabulary()->getSupportsFullScan());
		self::assertSame($source->score('cheap meeting'), $loaded->score('cheap meeting'));
	}
}
