<?php

/**
 * TokenizerFactory class file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Tokenizer;

use Belisoful\Bayesian\Exception\InvalidValueException;

/**
 * TokenizerFactory class.
 *
 * Static helpers shared by the tokenizers (through {@see TokenizerTrait}) and the
 * classifiers:
 *
 * - {@see export()} / {@see restore()} turn an {@see TokenizerInterface} into a JSON-safe
 *   `['class' => FQN, 'config' => [...]]` state and back.  Restoring only ever instantiates a
 *   class that exists and implements {@see TokenizerInterface} — a stored payload cannot make
 *   the loader construct an arbitrary class.  {@see restore()} prefers to configure a copy of an
 *   existing instance of the same class (so what the application set up beyond the saved
 *   settings is kept), and falls back to constructing a fresh one.
 * - {@see scrubText()} normalizes input to valid UTF-8 before it reaches a `/u` regex or the
 *   `mb_*` functions.  Invalid byte sequences are replaced; without this, a single
 *   bad byte makes `preg_match_all` fail and silently turns a whole document into an empty
 *   feature vector.
 * - {@see assertPattern()} / {@see checkPregError()} turn regex configuration and matching
 *   errors into exceptions instead of empty results.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
final class TokenizerFactory
{
	/** @var array<string, class-string<TokenizerInterface>> The names this library's tokenizers are saved under. */
	private const NAMES = [
		'word' => WordTokenizer::class,
		'ngram' => NGramTokenizer::class,
		'regex' => RegexTokenizer::class,
		'chain' => TokenizerChain::class,
	];

	/**
	 * @var array<string, string> The class names prado-bayesian 0.1 and 0.2 saved, and the name
	 * each has here.  A saved model outlives the package that wrote it, so entries stay.
	 */
	private const FORMER_CLASSES = [
		'Belisoful\Prado\Util\Bayesian\Tokenizer\TWordTokenizer' => 'word',
		'Belisoful\Prado\Util\Bayesian\Tokenizer\TNGramTokenizer' => 'ngram',
		'Belisoful\Prado\Util\Bayesian\Tokenizer\TRegexTokenizer' => 'regex',
		'Belisoful\Prado\Util\Bayesian\Tokenizer\TBayesianTokenizerChain' => 'chain',
	];

	/**
	 * Serializes a tokenizer into a JSON-safe state array.
	 * @param TokenizerInterface $tokenizer The tokenizer.
	 * @return array{class: string, config: array<string, mixed>} The state.
	 */
	public static function export(TokenizerInterface $tokenizer): array
	{
		return ['class' => array_search($tokenizer::class, self::NAMES, true) ?: $tokenizer::class, 'config' => $tokenizer->exportConfig()];
	}

	/**
	 * Recreates a tokenizer from a state array produced by {@see export()}.
	 *
	 * When `$current` is an instance of the stored class, a copy of it is configured and
	 * returned; `$current` itself is never changed, so another classifier may be using it.
	 * Otherwise a new instance is constructed.  Returns null when
	 * the state has no usable class name (the caller keeps its current tokenizer).
	 * @param array<string, mixed> $state The state.
	 * @param ?TokenizerInterface $current The tokenizer to copy when its class matches.
	 * @throws InvalidValueException When the stored class does not exist, is not a tokenizer,
	 * or cannot be constructed without arguments.
	 * @return ?TokenizerInterface The restored tokenizer, or null when the state names no class.
	 */
	public static function restore(array $state, ?TokenizerInterface $current = null): ?TokenizerInterface
	{
		$class = $state['class'] ?? null;
		if (!is_string($class) || $class === '') {
			return null;
		}
		$class = ltrim($class, '\\');
		$class = self::NAMES[self::FORMER_CLASSES[$class] ?? $class] ?? $class;
		if (!class_exists($class) || !is_a($class, TokenizerInterface::class, true)) {
			throw new InvalidValueException('bayesian_tokenizer_class_invalid', $class);
		}
		$config = $state['config'] ?? [];
		$config = is_array($config) ? $config : [];
		if ($current !== null && $current::class === $class) {
			$copy = clone $current;
			$copy->importConfig($config);
			return $copy;
		}
		$reflection = new \ReflectionClass($class);
		if (!$reflection->isInstantiable() || ($reflection->getConstructor()?->getNumberOfRequiredParameters() ?? 0) > 0) {
			throw new InvalidValueException('bayesian_tokenizer_class_invalid', $class);
		}
		/** @var TokenizerInterface $tokenizer */
		$tokenizer = new $class();
		$tokenizer->importConfig($config);
		return $tokenizer;
	}

	/**
	 * Replaces invalid UTF-8 byte sequences with PHP's substitute character — `?` unless
	 * `mb_substitute_character()` set another — so the text is safe for `/u` regexes and `mb_*`
	 * functions.  Valid text is returned unchanged.
	 * @param string $text The text.
	 * @return string The scrubbed text.
	 */
	public static function scrubText(string $text): string
	{
		if ($text === '' || mb_check_encoding($text, 'UTF-8')) {
			return $text;
		}
		return (string) mb_convert_encoding($text, 'UTF-8', 'UTF-8');
	}

	/**
	 * Validates that a string is a compilable PCRE pattern.
	 * @param string $pattern The pattern.
	 * @throws InvalidValueException When the pattern does not compile.
	 */
	public static function assertPattern(string $pattern): void
	{
		if ($pattern === '') {
			throw new InvalidValueException('bayesian_tokenizer_pattern_invalid', $pattern, 'empty pattern');
		}
		$reason = null;
		set_error_handler(static function (int $severity, string $message) use (&$reason): bool {
			$reason = $message;
			return true;
		});
		try {
			$result = preg_match($pattern, '');
		} finally {
			restore_error_handler();
		}
		if ($result === false) {
			throw new InvalidValueException('bayesian_tokenizer_pattern_invalid', $pattern, $reason ?? preg_last_error_msg());
		}
	}

	/**
	 * Throws when the last `preg_*` call failed (backtrack/recursion limit, bad UTF-8, ...).
	 * A failed match must not be mistaken for "no tokens".
	 * @param string $pattern The pattern that was run, for the error message.
	 * @throws InvalidValueException When the last PCRE call reported an error.
	 */
	public static function checkPregError(string $pattern): void
	{
		if (preg_last_error() !== PREG_NO_ERROR) {
			throw new InvalidValueException('bayesian_tokenizer_pattern_failed', $pattern, preg_last_error_msg());
		}
	}
}
