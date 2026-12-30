<?php

/**
 * StorageException class file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Exception;

/**
 * StorageException class.
 *
 * A storage could not read or write.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
class StorageException extends \RuntimeException implements BayesianException
{
	use ErrorCodeTrait;
}
