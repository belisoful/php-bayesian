<?php

namespace Belisoful\Bayesian\Test\Unit\Exception;

use Belisoful\Bayesian\Exception\BayesianException;
use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\Exception\Messages;
use PHPUnit\Framework\TestCase;

class MessagesTest extends TestCase
{
	/** @return array<string, string> The source files by path. */
	private function sources(): array
	{
		$sources = [];
		foreach (new \RecursiveIteratorIterator(new \RecursiveDirectoryIterator(__DIR__ . '/../../../src', \FilesystemIterator::SKIP_DOTS)) as $file) {
			$sources[(string) $file] = (string) file_get_contents((string) $file);
		}
		self::assertGreaterThan(40, count($sources));
		return $sources;
	}

	public function testEveryCodeThatIsThrownHasAMessageAndTheReverse(): void
	{
		$thrown = [];
		foreach ($this->sources() as $path => $source) {
			if (basename($path) !== 'Messages.php') {
				preg_match_all("/'(bayesian_[a-z_]+)'/", $source, $matches);
				$thrown = array_merge($thrown, $matches[1]);
			}
		}
		$thrown = array_values(array_unique(array_diff($thrown, ['bayesian_models'])));
		$known = array_keys(Messages::TEMPLATES);
		sort($thrown);
		sort($known);
		self::assertSame($thrown, $known);
	}

	public function testTheLibraryNamesNoFramework(): void
	{
		foreach ($this->sources() as $path => $source) {
			// Only the class names in models saved by prado-bayesian, and that package's name.
			$source = preg_replace(["/^.*Belisoful.Prado.Util.Bayesian.Tokenizer.*$/m", '/prado-bayesian/'], '', $source);
			self::assertDoesNotMatchRegularExpression('/prado|TComponent|TDb[A-Z]/i', (string) $source, $path);
		}
	}

	public function testAnExceptionCarriesItsCodeArgumentsAndCause(): void
	{
		$cause = new \RuntimeException('why');
		$e = new InvalidValueException('bayesian_storage_name_invalid', 'a/b', $cause);
		self::assertInstanceOf(BayesianException::class, $e);
		self::assertInstanceOf(\InvalidArgumentException::class, $e);
		self::assertSame('bayesian_storage_name_invalid', $e->getErrorCode());
		self::assertSame(['a/b'], $e->getArguments());
		self::assertSame($cause, $e->getPrevious());
		self::assertStringContainsString('a/b', $e->getMessage());
		self::assertStringNotContainsString('{0}', $e->getMessage());
	}
}
