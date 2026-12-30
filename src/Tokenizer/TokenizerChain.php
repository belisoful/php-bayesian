<?php

/**
 * TokenizerChain class file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Tokenizer;

use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\Payload;

/**
 * TokenizerChain class.
 *
 * Composes several {@see TokenizerInterface} instances, concatenating their token streams in
 * registration order.  Use it to combine orthogonal feature views — for example, a
 * {@see WordTokenizer} for general words, a {@see RegexTokenizer} for email-address
 * recognition, and a {@see NGramTokenizer} for character-shape features — so the classifier
 * sees the union of their features.
 *
 * Tokenizers are kept in the order they were added; the chain re-runs each one over the same
 * input text and appends the results.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
class TokenizerChain implements TokenizerInterface
{
	use TokenizerTrait;

	/** @var TokenizerInterface[] The tokenizers, in chain order. */
	private array $tokenizers = [];

	/**
	 * Copies the members too, so configuring a copy leaves the original alone.
	 */
	public function __clone()
	{
		foreach ($this->tokenizers as $index => $tokenizer) {
			$this->tokenizers[$index] = clone $tokenizer;
		}
	}

	/**
	 * Tokenizes the text with every chain member and concatenates the results.  Each member
	 * sees the original text, not the previous member's output, so a chain composes
	 * complementary feature sets (words plus character n-grams, say) rather than piping one
	 * tokenizer into the next.  Duplicates are kept: a token produced by two members counts
	 * twice, which is what the multinomial event model expects.
	 * @param string $text The text to tokenize.
	 * @return string[] The concatenated tokens of every chain member, in order.
	 */
	public function tokenize(string $text): array
	{
		$tokens = [];
		foreach ($this->tokenizers as $tokenizer) {
			foreach ($tokenizer->tokenize($text) as $token) {
				$tokens[] = $token;
			}
		}
		return $tokens;
	}

	/**
	 * Appends a tokenizer to the chain.
	 * @param TokenizerInterface $tokenizer The tokenizer.
	 */
	public function addTokenizer(TokenizerInterface $tokenizer): void
	{
		$this->tokenizers[] = $tokenizer;
	}

	/**
	 * Removes a tokenizer from the chain by reference; subsequent calls to {@see tokenize()}
	 * no longer consult it.
	 * @param TokenizerInterface $tokenizer The tokenizer to remove.
	 * @return bool Whether the tokenizer was found and removed.
	 */
	public function removeTokenizer(TokenizerInterface $tokenizer): bool
	{
		foreach ($this->tokenizers as $index => $existing) {
			if ($existing === $tokenizer) {
				array_splice($this->tokenizers, $index, 1);
				return true;
			}
		}
		return false;
	}

	/**
	 * Returns the tokenizers in the chain, in execution order.
	 * @return TokenizerInterface[] The tokenizers.
	 */
	public function getTokenizers(): array
	{
		return $this->tokenizers;
	}

	/**
	 * Clears the chain.
	 */
	public function clear(): void
	{
		$this->tokenizers = [];
	}

	/**
	 * {@inheritDoc}
	 * @return array<string, mixed> A `tokenizers` list of exported member states, in chain order.
	 */
	public function exportConfig(): array
	{
		$members = [];
		foreach ($this->tokenizers as $tokenizer) {
			$members[] = TokenizerFactory::export($tokenizer);
		}
		return ['tokenizers' => $members];
	}

	/**
	 * {@inheritDoc}
	 *
	 * Replaces the chain members with those in the configuration, each a new object: a copy of
	 * the member of the same class at the same position, or a new one.
	 * @param array<string, mixed> $config The configuration.
	 * @throws InvalidValueException When a stored member class is not a tokenizer.
	 */
	public function importConfig(array $config): void
	{
		if (!isset($config['tokenizers']) || !is_array($config['tokenizers'])) {
			return;
		}
		$members = [];
		foreach (array_values($config['tokenizers']) as $index => $state) {
			if (!is_array($state)) {
				continue;
			}
			$restored = TokenizerFactory::restore(Payload::map($state), $this->tokenizers[$index] ?? null);
			if ($restored !== null) {
				$members[] = $restored;
			}
		}
		$this->tokenizers = $members;
	}
}
