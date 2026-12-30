<?php

namespace Belisoful\Bayesian\Test\Unit\Tokenizer;

use Belisoful\Bayesian\Tokenizer\TokenizerInterface;
use Belisoful\Bayesian\Tokenizer\TokenizerTrait;
use Belisoful\Bayesian\Tokenizer\WordTokenizer;
use PHPUnit\Framework\TestCase;

/** A tokenizer that takes the trait's defaults: no configuration properties at all. */
class BareTraitTokenizer implements TokenizerInterface
{
	use TokenizerTrait;

	public function tokenize(string $text): array
	{
		return $text === '' ? [] : [$this->normalizeText($text)];
	}
}

/** A tokenizer whose setters cover every branch of the trait's type coercion. */
class TypedTraitTokenizer implements TokenizerInterface
{
	use TokenizerTrait;
	private float $ratio = 1.0;
	private $label = 'none';
	private ?WordTokenizer $inner = null;

	public function tokenize(string $text): array
	{
		return $this->matchAll('/\w+/u', $text)[0] ?? [];
	}

	protected function getConfigProperties(): array
	{
		return ['Ratio', 'Label', 'Inner'];
	}

	public function getRatio(): float
	{
		return $this->ratio;
	}

	public function setRatio(float $value): void
	{
		$this->ratio = $value;
	}

	public function getLabel()
	{
		return $this->label;
	}

	// Deliberately untyped, to exercise the "no declared type" coercion branch.
	public function setLabel($value): void
	{
		$this->label = $value;
	}

	public function getInner(): ?WordTokenizer
	{
		return $this->inner;
	}

	public function setInner(?WordTokenizer $value): void
	{
		$this->inner = $value;
	}
}

class TokenizerTraitTest extends TestCase
{
	public function testDefaultConfigPropertiesAreEmpty()
	{
		$tokenizer = new BareTraitTokenizer();
		self::assertSame([], $tokenizer->exportConfig());
		// Importing anything is a no-op when no properties are declared.
		$tokenizer->importConfig(['anything' => 'ignored']);
		self::assertSame([], $tokenizer->exportConfig());
		self::assertSame(['abc'], $tokenizer->tokenize('ABC'));
	}

	public function testFloatSetterCoercesNumericStrings()
	{
		$tokenizer = new TypedTraitTokenizer();
		$tokenizer->importConfig(['ratio' => '2.5']);
		self::assertSame(2.5, $tokenizer->getRatio());
		$tokenizer->importConfig(['ratio' => 3]);
		self::assertSame(3.0, $tokenizer->getRatio());
	}

	public function testFloatSetterFallsBackToZeroForNonScalars()
	{
		$tokenizer = new TypedTraitTokenizer();
		$tokenizer->importConfig(['ratio' => ['nope']]);
		self::assertSame(0.0, $tokenizer->getRatio());
	}

	public function testUntypedSetterReceivesValueUnchanged()
	{
		$tokenizer = new TypedTraitTokenizer();
		$tokenizer->importConfig(['label' => ['a', 'b']]);
		self::assertSame(['a', 'b'], $tokenizer->getLabel());
	}

	public function testObjectTypedSetterReceivesValueUnchanged()
	{
		$tokenizer = new TypedTraitTokenizer();
		$inner = new WordTokenizer();
		$tokenizer->importConfig(['inner' => $inner]);
		self::assertSame($inner, $tokenizer->getInner());
	}

	public function testNullableSetterAcceptsNull()
	{
		$tokenizer = new TypedTraitTokenizer();
		$tokenizer->setInner(new WordTokenizer());
		$tokenizer->importConfig(['inner' => null]);
		self::assertNull($tokenizer->getInner());
	}

	public function testExportConfigReadsEveryDeclaredProperty()
	{
		$tokenizer = new TypedTraitTokenizer();
		$tokenizer->setRatio(0.25);
		$tokenizer->setLabel('x');
		$config = $tokenizer->exportConfig();
		self::assertSame(['ratio', 'label', 'inner'], array_keys($config));
		self::assertSame(0.25, $config['ratio']);
		self::assertSame('x', $config['label']);
		self::assertNull($config['inner']);
	}

	public function testMatchAllReturnsEmptyWhenNothingMatches()
	{
		$tokenizer = new TypedTraitTokenizer();
		self::assertSame([], $tokenizer->tokenize('...'));
		self::assertSame(['ab', 'cd'], $tokenizer->tokenize('ab cd'));
	}
}
