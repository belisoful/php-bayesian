<?php

/**
 * ConfigurationException class file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Exception;

/**
 * ConfigurationException class.
 *
 * Something the operation needs is missing or cannot be reached: a name, a storage, a server.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
class ConfigurationException extends \RuntimeException implements BayesianException
{
	use ErrorCodeTrait;
}
