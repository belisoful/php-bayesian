<?php

/**
 * NGramTokenizer class file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Tokenizer;

use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\Payload;

/**
 * NGramTokenizer class.
 *
 * Splits input into character- or word-level n-grams.  N-grams are short sequences of
 * consecutive units (`n` is the width) and are useful when the discriminating feature is
 * morphology — common in language identification, spam filtering across scripts, and
 * misspellings — or when the meaningful signal is multi-word phrases.
 *
 * Word n-grams reuse the {@see WordTokenizer} split; character n-grams slide across the raw
 * (lowercased) text.  Padded character n-grams emit the leading and trailing partials so the
 * model sees the boundaries; un-padded n-grams only emit complete-width windows.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
class NGramTokenizer implements TokenizerInterface
{
	use TokenizerTrait;

	/** The widest n-gram.  A saved model names its width, so an unbounded one could ask for any amount of memory. */
	public const MAX_N = 255;

	/** @var int The most bytes one text may turn into, over all its n-grams. */
	private const MAX_OUTPUT = 1 << 25;

	/** @var int The number of recent character n-grams kept to share the strings of repeated ones. */
	private const RECENT_SLOTS = 16384;

	/** @var int The n-gram width (>= 1). */
	private int $n = 3;

	/** @var bool Whether to operate on character-level n-grams (true) or word-level (false). */
	private bool $characters = true;

	/** @var bool Whether to emit the padded boundary n-grams (character mode only). */
	private bool $pad = true;

	/** @var WordTokenizer The word tokenizer reused in word mode. */
	private WordTokenizer $wordTokenizer;

	/**
	 * Initializes the tokenizer with a default {@see WordTokenizer} for word mode.
	 */
	public function __construct()
	{
		$this->wordTokenizer = new WordTokenizer();
	}

	/**
	 * Copies the word tokenizer too, so configuring a copy leaves the original alone.
	 */
	public function __clone()
	{
		$this->wordTokenizer = clone $this->wordTokenizer;
	}

	/**
	 * Tokenizes text.  In character mode, runs of whitespace are collapsed to a single space
	 * and leading/trailing whitespace is trimmed first, so `" ab "` and `"ab"` produce the
	 * same n-grams and whitespace-only input yields no tokens.  Invalid UTF-8 is replaced.
	 * Character units are Unicode code points (a base letter and a following
	 * combining mark are two units).
	 * @param string $text The text to tokenize.
	 * @throws InvalidValueException When the n-grams would take too much memory.
	 * @return string[] The n-gram tokens, in order.
	 */
	public function tokenize(string $text): array
	{
		$text = $this->normalizeText($text);
		if ($this->characters) {
			$text = trim((string) preg_replace('/\s+/u', ' ', $text));
			return $this->characterNGrams($text);
		}
		return $this->wordNGrams($text);
	}

	/**
	 * Builds character n-grams from the (already-lowercased) text.
	 * @param string $text The text.
	 * @return string[] The n-grams.
	 */
	private function characterNGrams(string $text): array
	{
		if ($text === '') {
			return [];
		}
		$n = $this->n;
		if ($n <= 1) {
			return $this->splitCharacters($text);
		}
		$count = mb_strlen($text, 'UTF-8');
		if ($count < $n) {
			if ($this->pad) {
				return [$this->mbPad($text, $n, STR_PAD_RIGHT)];
			}
			return [];
		}
		self::assertOutput((strlen($text) + $n) * $n);
		$tokens = [];
		if ($this->pad) {
			$head = mb_substr($text, 0, $n - 1, 'UTF-8');
			for ($i = 1; $i < $n; $i++) {
				$tokens[] = $this->mbPad(mb_substr($head, 0, $i, 'UTF-8'), $n, STR_PAD_RIGHT);
			}
		}
		// The window slides over the bytes of the text, without an array of its characters.
		// $recent holds one n-gram per slot, so that most repeats share a string.  A slot is
		// overwritten and never searched, so no text can make the lookup slow.
		$recent = array_fill(0, self::RECENT_SLOTS, '');
		$length = strlen($text);
		$ascii = $length === $count;
		$start = 0;
		$end = strlen(mb_substr($text, 0, $n, 'UTF-8'));
		while (true) {
			$token = substr($text, $start, $end - $start);
			$slot = crc32($token) % self::RECENT_SLOTS;
			if ($recent[$slot] === $token) {
				$token = $recent[$slot];
			} else {
				$recent[$slot] = $token;
			}
			$tokens[] = $token;
			if ($end >= $length) {
				break;
			}
			if ($ascii) {
				$start++;
				$end++;
				continue;
			}
			// Step both ends past the continuation bytes (10xxxxxx) of one UTF-8 character.
			do {
				$start++;
			} while ((ord($text[$start]) & 0xC0) === 0x80);
			do {
				$end++;
			} while ($end < $length && (ord($text[$end]) & 0xC0) === 0x80);
		}
		if ($this->pad) {
			$tail = mb_substr($text, 1 - $n, null, 'UTF-8');
			for ($i = $n - 1; $i > 0; $i--) {
				$tokens[] = $this->mbPad(mb_substr($tail, -$i, null, 'UTF-8'), $n, STR_PAD_LEFT);
			}
		}
		return $tokens;
	}

	/**
	 * Builds word n-grams from the text by tokenizing with the inner {@see WordTokenizer}.
	 * @param string $text The text.
	 * @return string[] The word n-grams, joined by a single space.
	 */
	private function wordNGrams(string $text): array
	{
		$words = $this->wordTokenizer->tokenize($text);
		$n = $this->n;
		if ($n <= 1) {
			return $words;
		}
		$count = count($words);
		if ($count < $n) {
			return [];
		}
		self::assertOutput(strlen($text) * $n);
		$tokens = [];
		for ($i = 0; $i <= $count - $n; $i++) {
			$token = $words[$i];
			for ($j = $i + 1; $j < $i + $n; $j++) {
				$token .= ' ' . $words[$j];
			}
			$tokens[] = $token;
		}
		return $tokens;
	}

	/**
	 * Splits a string into an array of single-character units, multibyte-safe.
	 * @param string $text The text.
	 * @return string[] The character units.
	 */
	private function splitCharacters(string $text): array
	{
		return $text === '' ? [] : mb_str_split($text, 1, 'UTF-8');
	}

	/**
	 * Refuses a text whose n-grams would exhaust the memory, which no caller could catch.
	 * @param int $bytes The bytes the n-grams hold together, at most.
	 * @throws InvalidValueException When there are too many.
	 */
	private static function assertOutput(int $bytes): void
	{
		if ($bytes > self::MAX_OUTPUT) {
			throw new InvalidValueException('bayesian_document_too_large', (string) $bytes, 'n-gram bytes', (string) self::MAX_OUTPUT);
		}
	}

	/**
	 * Pads a string to a target character length with spaces, multibyte-safe.
	 *
	 * PHP's {@see str_pad()} counts bytes, which under-pads multibyte strings.  This helper
	 * counts characters via {@see mb_strlen()} so the result has the correct character width.
	 * @param string $text The text to pad.
	 * @param int $length The target character length.
	 * @param int $type STR_PAD_RIGHT or STR_PAD_LEFT.
	 * @return string The padded string.
	 */
	private function mbPad(string $text, int $length, int $type): string
	{
		$padding = $length - mb_strlen($text, 'UTF-8');
		if ($padding <= 0) {
			return $text;
		}
		$pad = str_repeat(' ', $padding);
		return $type === STR_PAD_RIGHT ? $text . $pad : $pad . $text;
	}

	/**
	 * Returns the n-gram width.
	 * @return int The width.
	 */
	public function getN(): int
	{
		return $this->n;
	}

	/**
	 * Sets the n-gram width; values < 1 are clamped to 1.
	 * @param int $value The width.
	 * @throws InvalidValueException When the width is above {@see MAX_N}.
	 */
	public function setN(int $value): void
	{
		if ($value > self::MAX_N) {
			throw new InvalidValueException('bayesian_tokenizer_width_invalid', (string) $value, (string) self::MAX_N);
		}
		$this->n = $value < 1 ? 1 : $value;
	}

	/**
	 * Returns whether the tokenizer emits character (true) or word (false) n-grams.
	 * @return bool The mode.
	 */
	public function getCharacters(): bool
	{
		return $this->characters;
	}

	/**
	 * Sets the n-gram mode.
	 * @param bool $value True for character n-grams, false for word n-grams.
	 */
	public function setCharacters(bool $value): void
	{
		$this->characters = $value;
	}

	/**
	 * Returns whether boundary-padded n-grams are emitted (character mode).
	 * @return bool The padding flag.
	 */
	public function getPad(): bool
	{
		return $this->pad;
	}

	/**
	 * Sets the boundary-padding flag (character mode only).
	 * @param bool $value The flag.
	 */
	public function setPad(bool $value): void
	{
		$this->pad = $value;
	}

	/**
	 * {@inheritDoc}
	 * @return string[] `N`, `Characters`, `Pad` (the nested word tokenizer is handled separately).
	 */
	protected function getConfigProperties(): array
	{
		return ['N', 'Characters', 'Pad'];
	}

	/**
	 * {@inheritDoc}
	 * @return array<string, mixed> The `n`, `characters`, `pad`, and nested `wordTokenizer` settings.
	 */
	public function exportConfig(): array
	{
		return $this->exportConfigProperties() + ['wordTokenizer' => $this->wordTokenizer->exportConfig()];
	}

	/**
	 * {@inheritDoc}
	 * @param array<string, mixed> $config The configuration.
	 */
	public function importConfig(array $config): void
	{
		$this->importConfigProperties($config);
		if (isset($config['wordTokenizer']) && is_array($config['wordTokenizer'])) {
			$this->wordTokenizer->importConfig(Payload::map($config['wordTokenizer']));
		}
	}

	/**
	 * Returns the inner word tokenizer used in word n-gram mode.
	 * @return WordTokenizer The word tokenizer.
	 */
	public function getWordTokenizer(): WordTokenizer
	{
		return $this->wordTokenizer;
	}

	/**
	 * Sets the inner word tokenizer used in word n-gram mode.
	 * @param WordTokenizer $value The word tokenizer.
	 */
	public function setWordTokenizer(WordTokenizer $value): void
	{
		$this->wordTokenizer = $value;
	}
}
