<?php

/**
 * ModelConverter class file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian;

use Belisoful\Bayesian\Classifier\BernoulliNaiveBayes;
use Belisoful\Bayesian\Classifier\ClassifierInterface;
use Belisoful\Bayesian\Classifier\ComplementNaiveBayes;
use Belisoful\Bayesian\Classifier\MultinomialNaiveBayes;
use Belisoful\Bayesian\Classifier\NaiveBayesClassifier;
use Belisoful\Bayesian\Exception\ConfigurationException;
use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\Storage\StorageInterface;
use Belisoful\Bayesian\Storage\TokenStorageInterface;

/**
 * ModelConverter class.
 *
 * Rewrites a whole-payload model into the per-token layout, so a model that has outgrown the
 * process it must be classified in can move to a backend that reads it a document at a time
 * without being retrained.
 *
 * The conversion itself is what a classifier already does: {@see load()} a payload into a
 * resident {@see Vocabulary}, point it at a {@see TokenStorageInterface}, and
 * {@see save()} — the classifier writes whichever layout the destination is in.  What this
 * class adds is picking the right classifier variant from the model's stored `kind` marker, so
 * a caller converting a directory of models need not know which of them is Bernoulli and which
 * is Complement, and packaging it as one tested operation with its edge cases handled.
 *
 * Only this direction is supported.  Going back — per-token to payload — would mean enumerating
 * the whole vocabulary, which the per-token layout deliberately does not expose (its point is
 * that the vocabulary need never be fully resident); retrain, or keep the payload copy.
 *
 * ```php
 * $converter = new ModelConverter();
 * $converter->convert($fileStorage, $sqlTokenStorage, 'comment-spam');
 * // or convert every model a backend holds:
 * $converter->convertAll($fileStorage, $sqlTokenStorage);
 * ```
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
class ModelConverter
{
	/**
	 * @var array<string, class-string<ClassifierInterface>> The classifier class for each `kind`
	 * marker.  A custom variant registers its own with {@see registerKind()}.
	 */
	private array $kinds = [
		'naive-bayes' => NaiveBayesClassifier::class,
		'multinomial-naive-bayes' => MultinomialNaiveBayes::class,
		'bernoulli-naive-bayes' => BernoulliNaiveBayes::class,
		'complement-naive-bayes' => ComplementNaiveBayes::class,
	];

	/**
	 * Registers the classifier class a `kind` marker maps to, for a custom classifier variant.
	 * @param string $kind The kind marker the variant writes into its saved payload.
	 * @param string $class The classifier class name.
	 * @throws InvalidValueException When the class does not implement {@see ClassifierInterface}.
	 */
	public function registerKind(string $kind, string $class): void
	{
		if (!class_exists($class) || !is_a($class, ClassifierInterface::class, true)) {
			throw new InvalidValueException('bayesian_classifier_class_invalid', $class);
		}
		$this->kinds[$kind] = $class;
	}

	/**
	 * Converts one whole-payload model into the per-token layout of the destination storage.
	 *
	 * The destination is written under `$destName`, or the source name when that is null, so a
	 * model can be converted in place (source and destination sharing one database) or copied
	 * under a new name.
	 * @param StorageInterface $source The storage holding the whole-payload model.
	 * @param TokenStorageInterface $destination The per-token storage to write into.
	 * @param string $name The model name in the source.
	 * @param ?string $destName The name to write under; the source name when null.
	 * @throws ConfigurationException When the source model does not exist.
	 * @throws InvalidValueException When the source model is already per-token, or its kind
	 * marker is one no classifier is registered for.
	 * @throws \Belisoful\Bayesian\Exception\InvalidOperationException When the destination is not in
	 * per-token mode.
	 */
	public function convert(StorageInterface $source, TokenStorageInterface $destination, string $name, ?string $destName = null): void
	{
		if (!$destination->getSupportsTokenLookup()) {
			throw new InvalidValueException('bayesian_convert_destination_not_token', $name);
		}
		$payload = $source->load($name);
		if ($payload === null) {
			throw new ConfigurationException('bayesian_classifier_model_missing', $name);
		}
		if (!empty($payload['tokenMode'])) {
			// load() on a per-token backend returns only the metadata, not the token statistics,
			// so a model already in that layout cannot be rebuilt through this path — and would
			// not need converting anyway.
			throw new InvalidValueException('bayesian_convert_source_already_token', $name);
		}
		$classifier = $this->classifierForKind(is_string($payload['kind'] ?? null) ? $payload['kind'] : '', $name);

		// Loading through the classifier (rather than importing the peeked payload) keeps the
		// kind check and the tokenizer restore in one place — the classifier's own load path.
		$classifier->setStorage($source);
		$classifier->load($name);

		$classifier->setStorage($destination);
		$classifier->setName($destName ?? $name);
		$classifier->save();
	}

	/**
	 * Converts every whole-payload model the source holds into the destination's per-token
	 * layout, keeping each model's name.
	 * @param StorageInterface $source The storage to read from.
	 * @param TokenStorageInterface $destination The per-token storage to write into.
	 * @throws InvalidValueException When the destination is not in per-token mode, or a
	 * source model's kind is unregistered.
	 * @return string[] The names of the models converted.
	 */
	public function convertAll(StorageInterface $source, TokenStorageInterface $destination): array
	{
		$converted = [];
		foreach ($source->list() as $name) {
			$this->convert($source, $destination, $name);
			$converted[] = $name;
		}
		return $converted;
	}

	/**
	 * Builds a classifier of the variant a `kind` marker names.
	 *
	 * An empty marker — an older payload saved before variants were distinguished — is treated
	 * as the base {@see NaiveBayesClassifier}, which is the variant that wrote it.
	 * @param string $kind The kind marker.
	 * @param string $name The model name, for the exception message.
	 * @throws InvalidValueException When no classifier is registered for the kind.
	 * @return ClassifierInterface The classifier.
	 */
	private function classifierForKind(string $kind, string $name): ClassifierInterface
	{
		if ($kind === '') {
			$kind = 'naive-bayes';
		}
		if (!isset($this->kinds[$kind])) {
			throw new InvalidValueException('bayesian_convert_kind_unknown', $name, $kind);
		}
		$class = $this->kinds[$kind];
		return new $class();
	}
}
