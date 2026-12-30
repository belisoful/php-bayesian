<?php

namespace Belisoful\Bayesian\Test\Unit\Tokenizer;

use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\Tokenizer\NGramTokenizer;
use Belisoful\Bayesian\Tokenizer\RegexTokenizer;
use Belisoful\Bayesian\Tokenizer\TokenizerChain;
use Belisoful\Bayesian\Tokenizer\WordTokenizer;
use PHPUnit\Framework\TestCase;

class TokenizerChainTest extends TestCase
{
	public function testEmptyChainProducesEmpty()
	{
		$chain = new TokenizerChain();
		self::assertSame([], $chain->tokenize('hello world'));
	}

	public function testChainConcatenatesTokenizers()
	{
		$chain = new TokenizerChain();
		$word = new WordTokenizer();
		$regex = new RegexTokenizer();
		$regex->setPattern('/([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})/');
		$chain->addTokenizer($word);
		$chain->addTokenizer($regex);
		$tokens = $chain->tokenize('Contact me at test@example.com today');
		self::assertContains('contact', $tokens);
		self::assertContains('me', $tokens);
		self::assertContains('at', $tokens);
		self::assertContains('today', $tokens);
		self::assertContains('test@example.com', $tokens);
	}

	public function testRemoveTokenizer()
	{
		$chain = new TokenizerChain();
		$word = new WordTokenizer();
		$chain->addTokenizer($word);
		self::assertTrue($chain->removeTokenizer($word));
		self::assertSame([], $chain->tokenize('hello'));
	}

	public function testRemoveTokenizerReturnsFalseWhenAbsent()
	{
		$chain = new TokenizerChain();
		$other = new WordTokenizer();
		self::assertFalse($chain->removeTokenizer($other));
	}

	public function testGetTokenizersReturnsInOrder()
	{
		$chain = new TokenizerChain();
		$first = new WordTokenizer();
		$second = new RegexTokenizer();
		$chain->addTokenizer($first);
		$chain->addTokenizer($second);
		self::assertSame([$first, $second], $chain->getTokenizers());
	}

	public function testClear()
	{
		$chain = new TokenizerChain();
		$chain->addTokenizer(new WordTokenizer());
		$chain->addTokenizer(new RegexTokenizer());
		$chain->clear();
		self::assertSame([], $chain->getTokenizers());
	}

	public function testExportConfigListsMembersWithClassAndConfig()
	{
		$chain = new TokenizerChain();
		$word = new WordTokenizer();
		$word->setMinLength(3);
		$regex = new RegexTokenizer();
		$regex->setLowercase(false);
		$chain->addTokenizer($word);
		$chain->addTokenizer($regex);
		$config = $chain->exportConfig();
		self::assertCount(2, $config['tokenizers']);
		self::assertSame('word', $config['tokenizers'][0]['class']);
		self::assertSame(3, $config['tokenizers'][0]['config']['minLength']);
		self::assertSame('regex', $config['tokenizers'][1]['class']);
		self::assertFalse($config['tokenizers'][1]['config']['lowercase']);
	}

	public function testEmptyChainExportsEmptyMemberList()
	{
		$chain = new TokenizerChain();
		self::assertSame(['tokenizers' => []], $chain->exportConfig());
	}

	public function testExportImportConfigRoundTrip()
	{
		$chain = new TokenizerChain();
		$word = new WordTokenizer();
		$word->setMinLength(3);
		$word->setStopWords(['the']);
		$ngram = new NGramTokenizer();
		$ngram->setN(2);
		$ngram->setCharacters(false);
		$chain->addTokenizer($word);
		$chain->addTokenizer($ngram);

		$restored = new TokenizerChain();
		$restored->importConfig($chain->exportConfig());
		$members = $restored->getTokenizers();
		self::assertCount(2, $members);
		self::assertInstanceOf(WordTokenizer::class, $members[0]);
		self::assertSame(3, $members[0]->getMinLength());
		self::assertSame(['the'], $members[0]->getStopWords());
		self::assertInstanceOf(NGramTokenizer::class, $members[1]);
		self::assertSame(2, $members[1]->getN());
		self::assertFalse($members[1]->getCharacters());
		self::assertSame($chain->exportConfig(), $restored->exportConfig());
		$text = 'the quick brown foxes';
		self::assertSame($chain->tokenize($text), $restored->tokenize($text));
	}

	public function testImportConfigReusesExistingMembersOfSameClass()
	{
		$chain = new TokenizerChain();
		$word = new WordTokenizer();
		$chain->addTokenizer($word);
		$chain->importConfig(['tokenizers' => [
			['class' => WordTokenizer::class, 'config' => ['minLength' => 5]],
			['class' => RegexTokenizer::class, 'config' => []],
		]]);
		$members = $chain->getTokenizers();
		self::assertCount(2, $members);
		self::assertSame($word, $members[0], 'a member of the same class at the same position is reconfigured in place');
		self::assertSame(5, $word->getMinLength());
		self::assertInstanceOf(RegexTokenizer::class, $members[1]);
	}

	public function testImportConfigWithoutTokenizersKeyKeepsMembers()
	{
		$chain = new TokenizerChain();
		$chain->addTokenizer(new WordTokenizer());
		$chain->importConfig([]);
		self::assertCount(1, $chain->getTokenizers());
		$chain->importConfig(['tokenizers' => 'nope']);
		self::assertCount(1, $chain->getTokenizers());
	}

	public function testImportConfigSkipsNonArrayAndClasslessEntries()
	{
		$chain = new TokenizerChain();
		$chain->importConfig(['tokenizers' => [
			'garbage',
			['config' => ['minLength' => 3]],
			['class' => WordTokenizer::class, 'config' => []],
		]]);
		$members = $chain->getTokenizers();
		self::assertCount(1, $members);
		self::assertInstanceOf(WordTokenizer::class, $members[0]);
	}

	public function testImportConfigRejectsNonTokenizerMemberClass()
	{
		$chain = new TokenizerChain();
		try {
			$chain->importConfig(['tokenizers' => [['class' => \stdClass::class]]]);
			self::fail('expected exception');
		} catch (InvalidValueException $e) {
			self::assertSame('bayesian_tokenizer_class_invalid', $e->getErrorCode());
		}
	}

	public function testNestedChainRoundTrips()
	{
		$inner = new TokenizerChain();
		$inner->addTokenizer(new RegexTokenizer());
		$outer = new TokenizerChain();
		$outer->addTokenizer(new WordTokenizer());
		$outer->addTokenizer($inner);
		$restored = new TokenizerChain();
		$restored->importConfig($outer->exportConfig());
		$members = $restored->getTokenizers();
		self::assertCount(2, $members);
		self::assertInstanceOf(TokenizerChain::class, $members[1]);
		self::assertCount(1, $members[1]->getTokenizers());
		self::assertSame($outer->tokenize('Hello world'), $restored->tokenize('Hello world'));
	}
}
