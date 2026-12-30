<?php

/**
 * InvalidValueException class file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Exception;

/**
 * InvalidValueException class.
 *
 * A value given to the library, or read from a saved model, is not one it can use.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
class InvalidValueException extends \InvalidArgumentException implements BayesianException
{
	use ErrorCodeTrait;
}
