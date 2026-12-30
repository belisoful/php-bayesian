<?php

namespace Belisoful\Bayesian\Test\Unit;

use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\Payload;
use PHPUnit\Framework\TestCase;

class PayloadTest extends TestCase
{
	public function testIntCoercesScalarsAndFallsBackOtherwise()
	{
		self::assertSame(3, Payload::int(3));
		self::assertSame(3, Payload::int(3.9));
		self::assertSame(1, Payload::int(true));
		self::assertSame(12, Payload::int('12'));
		self::assertSame(7, Payload::int(INF, 7));
		self::assertSame(7, Payload::int('twelve', 7));
		self::assertSame(7, Payload::int(null, 7));
		self::assertSame(7, Payload::int([], 7));
	}

	public function testFloatStringAndBoolCoerceScalarsAndFallBackOtherwise()
	{
		self::assertSame(2.5, Payload::float('2.5'));
		self::assertSame(2.0, Payload::float(2));
		self::assertSame(0.5, Payload::float(null, 0.5));
		self::assertSame('1.5', Payload::string(1.5));
		self::assertSame('1', Payload::string(true));
		self::assertSame('x', Payload::string([], 'x'));
		self::assertFalse(Payload::bool('0'));
		self::assertTrue(Payload::bool('yes'));
		self::assertTrue(Payload::bool([], true));
	}

	public function testFormatFloatNamesTheNonFiniteValues()
	{
		self::assertSame('NAN', Payload::formatFloat(NAN));
		self::assertSame('INF', Payload::formatFloat(INF));
		self::assertSame('-INF', Payload::formatFloat(-INF));
		self::assertSame('0.25', Payload::formatFloat(0.25));
	}

	public function testMapListAndTypedCollectionsConvertTheirEntries()
	{
		self::assertSame(['1' => 'a', 'b' => 'c'], Payload::map([1 => 'a', 'b' => 'c']));
		self::assertSame([], Payload::map('no'));
		self::assertSame(['a', 'b'], Payload::list([5 => 'a', 9 => 'b']));
		self::assertSame([], Payload::list(null));
		self::assertSame(['a' => 1, 'b' => 0], Payload::intMap(['a' => '1', 'b' => 'x']));
		self::assertSame(['a' => 1.5, 'b' => 0.0], Payload::floatMap(['a' => '1.5', 'b' => []]));
		self::assertSame(['1', 'x'], Payload::stringList([1, ['nested'], 'x']));
	}

	public function testEncodeTokenMetaDropsTheDerivedTotalsAndStampsTheLayout()
	{
		$json = Payload::encodeTokenMeta([
			'kind' => 'bernoulli',
			'totalDocuments' => 12,
			'vocabularySize' => 40,
			'tokenizer' => ['class' => 'WordTokenizer', 'Pattern' => '/\w+/u'],
			'label' => 'café',
		], 2);
		$decoded = json_decode($json, true);
		self::assertSame(
			['kind' => 'bernoulli', 'tokenizer' => ['class' => 'WordTokenizer', 'Pattern' => '/\w+/u'], 'label' => 'café', 'layoutVersion' => 2],
			$decoded
		);
		self::assertStringContainsString('"/\\\\w+/u"', $json, 'slashes are not escaped, backslashes are');
		self::assertStringContainsString('"café"', $json, 'unicode is written as is');
		self::assertSame('{"layoutVersion":3}', Payload::encodeTokenMeta(['totalDocuments' => 1], 3));
	}

	public function testEncodeTokenMetaRefusesWhatJsonCannotCarry()
	{
		try {
			Payload::encodeTokenMeta(['token' => "caf\xE9"], 2);
			self::fail('expected exception');
		} catch (InvalidValueException $e) {
			self::assertSame('bayesian_storage_encode_failed', $e->getErrorCode());
		}
	}

	public function testNumbersOutOfRangeDoNotWrapAround()
	{
		self::assertSame(3, Payload::int(1e30, 3));
		self::assertSame(3, Payload::int(NAN, 3));
		self::assertSame(3, Payload::int('1e30', 3));
		self::assertSame(5, Payload::count('5', 'm', 'token counts'));
		foreach ([-1, 1e30, PHP_INT_MAX] as $value) {
			try {
				Payload::count($value, 'm', 'token counts');
				self::fail('expected exception');
			} catch (InvalidValueException $e) {
				self::assertSame('bayesian_model_damaged', $e->getErrorCode());
			}
		}
	}
}
