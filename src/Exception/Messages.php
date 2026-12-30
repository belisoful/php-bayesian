<?php

/**
 * Messages class file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Exception;

/**
 * Messages class.
 *
 * The English message of every error code.  The codes are part of the public API and stay the
 * same between releases; the wording may change.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
final class Messages
{
	/** @var array<string, string> The messages by code; `{0}`, `{1}` stand for the arguments. */
	public const TEMPLATES = [
		'bayesian_category_required' => 'Bayesian training requires a non-empty category name.',
		'bayesian_storage_required' => 'Bayesian classifier requires a storage backend. Set one with setStorage() before save() or load().',
		'bayesian_storage_directory_required' => 'Bayesian file storage requires a directory. Set one with setDirectory().',
		'bayesian_storage_directory_unwritable' => 'Bayesian file storage cannot create or write the directory \'{0}\'.',
		'bayesian_storage_save_failed' => 'Bayesian file storage could not write model file \'{0}\'.',
		'bayesian_storage_encode_failed' => 'Bayesian file storage could not encode the model to JSON: {0}.',
		'bayesian_storage_pdo_missing' => 'Bayesian SQL storage requires the pdo extension (ext-pdo).',
		'bayesian_storage_pdo_connect_failed' => 'Bayesian SQL storage could not connect: {0}',
		'bayesian_storage_redis_missing' => 'Bayesian Redis storage requires the redis extension (ext-redis).',
		'bayesian_storage_redis_connect_failed' => 'Bayesian Redis storage could not connect to Redis at \'{0}\'.',
		'bayesian_training_set_empty' => 'Bayesian training set is empty: train at least one document into at least one category.',
		'bayesian_classifier_not_trained' => 'Bayesian classifier \'{0}\' has not been trained yet.',
		'bayesian_classifier_name_required' => 'Bayesian classifier requires a name before save(). Set one with setName().',
		'bayesian_classifier_model_missing' => 'Bayesian classifier model \'{0}\' is not present in the configured storage.',
		'bayesian_recommendation_candidates_empty' => 'Bayesian recommender requires at least one candidate item to score.',
		'bayesian_metric_label_required' => 'Bayesian metric calculation requires a non-empty label.',
		'bayesian_confusion_label_required' => 'Confusion matrix requires at least one label.',
		'bayesian_confusion_label_unknown' => 'Confusion matrix label \'{0}\' is not registered. Register it in the constructor.',
		'bayesian_classifier_class_invalid' => 'Bayesian classifier class \'{0}\' is invalid. It must implement ClassifierInterface.',
		'bayesian_storage_name_invalid' => 'Bayesian storage model name \'{0}\' is invalid: it may not be empty, start with a dot, contain a path separator or null byte, be longer than 191 characters (for SQL), or (for Redis) contain the reserved sequence \':__\' or be the key of the index.',
		'bayesian_storage_charset_invalid' => 'Bayesian SQL storage character set \'{0}\' is invalid: it must be a plain name ([A-Za-z0-9_]+).',
		'bayesian_storage_table_invalid' => 'Bayesian SQL storage table name \'{0}\' is invalid: it must be a plain SQL identifier ([A-Za-z_][A-Za-z0-9_]*) of at most 48 characters.',
		'bayesian_classifier_score_undefined' => 'Bayesian classifier \'{0}\' is trained but could not score the document: every category scored -INF or NaN. Check that training produced tokens.',
		'bayesian_classifier_kind_mismatch' => 'Bayesian classifier payload of kind \'{0}\' cannot be loaded into a classifier of kind \'{1}\'. Load it with the classifier class that saved it.',
		'bayesian_alpha_invalid' => 'Bayesian smoothing constant alpha must be a positive number of at most 1e12; \'{0}\' given.',
		'bayesian_tokenizer_class_invalid' => 'Bayesian tokenizer class \'{0}\' stored in the model is invalid. It must exist, implement TokenizerInterface and be constructible without arguments.',
		'bayesian_tokenizer_pattern_invalid' => 'Bayesian tokenizer pattern \'{0}\' does not compile: {1}.',
		'bayesian_tokenizer_pattern_failed' => 'Bayesian tokenizer pattern \'{0}\' failed to run: {1}.',
		'bayesian_tokenizer_width_invalid' => 'Bayesian n-gram width {0} is too large: it may be at most {1}.',
		'bayesian_category_invalid' => 'Bayesian category name \'{0}\' is invalid: it must be UTF-8 without null bytes, and at most 191 characters in a SQL storage.',
		'bayesian_document_too_large' => 'Bayesian document is too large: it has {0} {1} and the limit is {2}.',
		'bayesian_document_token_invalid' => 'Bayesian document holds a token that cannot be used: {0}.',
		'bayesian_model_damaged' => 'Bayesian model \'{0}\' is damaged: a number in its {1} cannot be a count.',
		'bayesian_storage_redis_read_failed' => 'Bayesian Redis storage could not read: {0}',
		'bayesian_storage_redis_client_unsupported' => 'Bayesian Redis storage cannot use this client: {0}.',
		'bayesian_storage_redis_write_failed' => 'Bayesian Redis storage could not write key \'{0}\' (Redis rejected the command): {1}',
		'bayesian_recommender_category_unknown' => 'Bayesian recommender positive category \'{0}\' is not a trained category of its classifier (trained: {1}). Set PositiveCategory to one of them.',
		'bayesian_vocabulary_full_scan_unavailable' => 'Bayesian vocabulary for model \'{0}\' is storage-backed and cannot be enumerated. Read per token, or load the model into a Vocabulary.',
		'bayesian_vocabulary_readonly' => 'Bayesian vocabulary for model \'{0}\' is storage-backed and is written through its storage, not directly.',
		'bayesian_storage_token_mode_required' => 'Bayesian storage is not configured for per-token lookup. Set the mode to "token" on the storage, or use a classifier backed by whole-payload storage.',
		'bayesian_classifier_aggregate_missing' => 'Bayesian model \'{0}\' is missing the \'{1}\' aggregate its classifier needs, and its per-token storage keeps no token histograms to compute it from. Use a storage implementing HistogramStorageInterface, or re-save the model from a resident vocabulary.',
		'bayesian_storage_mode_invalid' => 'Bayesian SQL storage mode \'{0}\' is invalid. Use \'payload\' or \'token\'.',
		'bayesian_storage_histogram_mode_invalid' => 'Bayesian SQL storage histogram mode \'{0}\' is invalid. Use \'immediate\', \'deferred\' or \'periodic\'.',
		'bayesian_classifier_token_mode_payload' => 'Bayesian model \'{0}\' is stored per token and cannot be loaded through whole-payload storage. Set the mode to "token" on the storage that reads it.',
		'bayesian_convert_destination_not_token' => 'Bayesian model conversion requires a per-token destination. Set the mode to "token" on the destination storage.',
		'bayesian_convert_source_already_token' => 'Bayesian model \'{0}\' is already stored per token; there is nothing to convert.',
		'bayesian_convert_kind_unknown' => 'Bayesian model \'{0}\' has an unknown classifier kind \'{1}\'. Register it with the converter\'s registerKind() before converting.',
		'bayesian_model_format_unsupported' => 'Bayesian model \'{0}\' was saved in payload format version {1}, but this release reads versions up to {2}. Upgrade the library to load it.',
		'bayesian_storage_layout_unsupported' => 'Bayesian model \'{0}\' is stored in per-token layout version {1}, but this release reads layouts up to {2}. Upgrade the library to load it.',
		'bayesian_calibration_temperature_invalid' => 'Bayesian calibration temperature must be a positive finite number; \'{0}\' given.',
		'bayesian_calibration_parameters_invalid' => 'Bayesian calibration parameters must be finite numbers; slope \'{0}\' and intercept \'{1}\' given.',
		'bayesian_calibration_samples_mismatch' => 'Bayesian calibration received {0} predictions but {1} labels; the two lists must pair up.',
		'bayesian_calibration_set_empty' => 'Bayesian calibration needs at least one usable labeled example, and received none.',
		'bayesian_tagger_label_reserved' => 'Bayesian tagger label \'{0}\' is reserved: it is the background category every document is counted in. Set BackgroundCategory to another name.',
		'bayesian_storage_connection_required' => 'Bayesian SQL storage requires a connection. Give one to the constructor or to setConnection().',
		'bayesian_storage_driver_unsupported' => 'Bayesian SQL storage does not support the \'{0}\' driver. Use sqlite, mysql or pgsql.',
		'bayesian_storage_statement_failed' => 'Bayesian SQL storage statement failed: {0}',
	];

	/**
	 * Makes the message of a code.
	 * @param string $errorCode The code.
	 * @param string[] $arguments The arguments.
	 * @return string The message; the code itself when it has none.
	 */
	public static function format(string $errorCode, array $arguments): string
	{
		$places = [];
		foreach (array_values($arguments) as $index => $argument) {
			$places['{' . $index . '}'] = $argument;
		}
		return strtr(self::TEMPLATES[$errorCode] ?? $errorCode, $places);
	}
}
