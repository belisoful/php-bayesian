<?php

namespace Belisoful\Bayesian\Test\Unit\Tokenizer;

use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\Tokenizer\NGramTokenizer;
use Belisoful\Bayesian\Tokenizer\RegexTokenizer;
use Belisoful\Bayesian\Tokenizer\TokenizerChain;
use Belisoful\Bayesian\Tokenizer\TokenizerFactory;
use Belisoful\Bayesian\Tokenizer\TokenizerInterface;
use Belisoful\Bayesian\Tokenizer\WordTokenizer;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;

class TokenizerFactoryTest extends TestCase
{
	public function testExportRecordsClassAndConfig()
	{
		$tokenizer = new WordTokenizer();
		$tokenizer->setMinLength(3);
		$tokenizer->setStopWords(['the', 'and']);
		$state = TokenizerFactory::export($tokenizer);
		self::assertSame('word', $state['class']);
		self::assertSame($tokenizer->exportConfig(), $state['config']);
		self::assertSame(3, $state['config']['minLength']);
		self::assertSame(['the', 'and'], $state['config']['stopWords']);
	}

	public function testRestoreCreatesConfiguredInstance()
	{
		$tokenizer = new NGramTokenizer();
		$tokenizer->setN(5);
		$tokenizer->setCharacters(false);
		$tokenizer->setPad(false);
		$state = TokenizerFactory::export($tokenizer);
		$restored = TokenizerFactory::restore($state);
		self::assertInstanceOf(NGramTokenizer::class, $restored);
		self::assertNotSame($tokenizer, $restored);
		self::assertSame(5, $restored->getN());
		self::assertFalse($restored->getCharacters());
		self::assertFalse($restored->getPad());
	}

	public function testRestoreAcceptsLeadingBackslashInClassName()
	{
		$restored = TokenizerFactory::restore(['class' => '\\' . RegexTokenizer::class, 'config' => ['lowercase' => false]]);
		self::assertInstanceOf(RegexTokenizer::class, $restored);
		self::assertFalse($restored->getLowercase());
	}

	public function testRestoreReturnsNullWithoutClass()
	{
		self::assertNull(TokenizerFactory::restore([]));
		self::assertNull(TokenizerFactory::restore(['class' => '', 'config' => ['minLength' => 3]]));
		self::assertNull(TokenizerFactory::restore(['class' => null]));
		self::assertNull(TokenizerFactory::restore(['class' => 42]));
	}

	public function testRestoreReturnsNullWithoutClassEvenWhenCurrentGiven()
	{
		$current = new WordTokenizer();
		self::assertNull(TokenizerFactory::restore(['config' => ['minLength' => 9]], $current));
		self::assertSame(2, $current->getMinLength(), 'the current tokenizer is left untouched');
	}

	public function testRestoreThrowsForMissingClass()
	{
		try {
			TokenizerFactory::restore(['class' => 'Nope\\Missing\\Tokenizer']);
			self::fail('expected exception');
		} catch (InvalidValueException $e) {
			self::assertSame('bayesian_tokenizer_class_invalid', $e->getErrorCode());
		}
	}

	public function testRestoreThrowsForNonTokenizerClass()
	{
		try {
			TokenizerFactory::restore(['class' => \stdClass::class]);
			self::fail('expected exception');
		} catch (InvalidValueException $e) {
			self::assertSame('bayesian_tokenizer_class_invalid', $e->getErrorCode());
		}
	}

	public function testRestoreConfiguresACopyOfTheCurrentTokenizer()
	{
		$current = new WordTokenizer();
		$restored = TokenizerFactory::restore(
			['class' => WordTokenizer::class, 'config' => ['minLength' => 4, 'stopWords' => ['foo']]],
			$current
		);
		self::assertNotSame($current, $restored);
		self::assertInstanceOf(WordTokenizer::class, $restored);
		self::assertSame(4, $restored->getMinLength());
		self::assertSame(['foo'], $restored->getStopWords());
		self::assertSame(2, $current->getMinLength());
	}

	public function testRestoreReplacesCurrentWhenClassDiffers()
	{
		$current = new WordTokenizer();
		$restored = TokenizerFactory::restore(['class' => RegexTokenizer::class, 'config' => []], $current);
		self::assertInstanceOf(RegexTokenizer::class, $restored);
		self::assertNotSame($current, $restored);
	}

	public function testRestoreIgnoresNonArrayConfig()
	{
		$restored = TokenizerFactory::restore(['class' => WordTokenizer::class, 'config' => 'garbage']);
		self::assertInstanceOf(WordTokenizer::class, $restored);
		self::assertSame(2, $restored->getMinLength());
	}

	public function testExportRestoreRoundTripForEveryTokenizer()
	{
		$chain = new TokenizerChain();
		$chain->addTokenizer(new WordTokenizer());
		$chain->addTokenizer(new NGramTokenizer());
		foreach ([new WordTokenizer(), new RegexTokenizer(), new NGramTokenizer(), $chain] as $tokenizer) {
			$restored = TokenizerFactory::restore(TokenizerFactory::export($tokenizer));
			self::assertInstanceOf(TokenizerInterface::class, $restored);
			self::assertSame($tokenizer::class, $restored::class);
			self::assertSame($tokenizer->exportConfig(), $restored->exportConfig());
			self::assertSame($tokenizer->tokenize('Hello wonderful world'), $restored->tokenize('Hello wonderful world'));
		}
	}

	public function testScrubTextReplacesInvalidUtf8()
	{
		$input = "caf\xE9 ok";
		self::assertFalse(mb_check_encoding($input, 'UTF-8'));
		$scrubbed = TokenizerFactory::scrubText($input);
		self::assertTrue(mb_check_encoding($scrubbed, 'UTF-8'));
		self::assertStringContainsString('caf', $scrubbed);
		self::assertStringContainsString(' ok', $scrubbed);
	}

	public function testScrubTextReturnsValidTextUnchanged()
	{
		self::assertSame('', TokenizerFactory::scrubText(''));
		self::assertSame('café ok 啊', TokenizerFactory::scrubText('café ok 啊'));
	}

	public function testAssertPatternAcceptsValidPattern()
	{
		TokenizerFactory::assertPattern('/[a-z]+/u');
		TokenizerFactory::assertPattern('/(a+)+$/');
		$this->addToAssertionCount(1);
	}

	public function testAssertPatternRejectsUnbalancedPattern()
	{
		try {
			TokenizerFactory::assertPattern('/(a+/');
			self::fail('expected exception');
		} catch (InvalidValueException $e) {
			self::assertSame('bayesian_tokenizer_pattern_invalid', $e->getErrorCode());
			self::assertStringContainsString('/(a+/', $e->getMessage());
		}
	}

	public function testAssertPatternRejectsEmptyPattern()
	{
		try {
			TokenizerFactory::assertPattern('');
			self::fail('expected exception');
		} catch (InvalidValueException $e) {
			self::assertSame('bayesian_tokenizer_pattern_invalid', $e->getErrorCode());
		}
	}

	public function testAssertPatternRejectsMissingDelimiter()
	{
		try {
			TokenizerFactory::assertPattern('abc');
			self::fail('expected exception');
		} catch (InvalidValueException $e) {
			self::assertSame('bayesian_tokenizer_pattern_invalid', $e->getErrorCode());
		}
	}

	public function testAssertPatternDoesNotLeakErrorHandler()
	{
		$handler = static fn (): bool => true;
		set_error_handler($handler);
		try {
			try {
				TokenizerFactory::assertPattern('/(a+/');
			} catch (InvalidValueException $e) {
				// expected
			}
			// restore_error_handler() inside the factory must return to OUR handler, not remove it.
			$active = set_error_handler(null);
			restore_error_handler();
			self::assertSame($handler, $active);
		} finally {
			restore_error_handler();
		}
	}

	public function testCheckPregErrorIsSilentAfterSuccessfulMatch()
	{
		preg_match('/a/', 'a');
		TokenizerFactory::checkPregError('/a/');
		$this->addToAssertionCount(1);
	}

	public function testCheckPregErrorThrowsAfterBacktrackLimit()
	{
		$result = @preg_match('/(a+)+$/', str_repeat('a', 5000) . 'b');
		self::assertFalse($result);
		try {
			TokenizerFactory::checkPregError('/(a+)+$/');
			self::fail('expected exception');
		} catch (InvalidValueException $e) {
			self::assertSame('bayesian_tokenizer_pattern_failed', $e->getErrorCode());
			self::assertStringContainsString('/(a+)+$/', $e->getMessage());
		}
	}

	public static function names(): array
	{
		$former = 'Belisoful\\Prado\\Util\\Bayesian\\Tokenizer\\';
		return [
			'word' => ['word', $former . 'TWordTokenizer', WordTokenizer::class],
			'ngram' => ['ngram', $former . 'TNGramTokenizer', NGramTokenizer::class],
			'regex' => ['regex', $former . 'TRegexTokenizer', RegexTokenizer::class],
			'chain' => ['chain', $former . 'TBayesianTokenizerChain', TokenizerChain::class],
		];
	}

	#[DataProvider('names')]
	public function testEveryNameATokenizerWasSavedUnderRestoresIt(string $name, string $former, string $class): void
	{
		foreach ([$name, $former, '\\' . $former, $class] as $saved) {
			self::assertSame($class, TokenizerFactory::restore(['class' => $saved, 'config' => []])::class, $saved);
		}
		self::assertSame($name, TokenizerFactory::export(new $class())['class']);
	}

	public function testASubclassIsSavedUnderItsOwnName()
	{
		// Saved as "word" it would come back as the class it extends.
		$tokenizer = new class () extends WordTokenizer {
		};
		self::assertSame($tokenizer::class, TokenizerFactory::export($tokenizer)['class']);
	}
}
