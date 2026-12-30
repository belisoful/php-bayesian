<?php

/**
 * InvalidOperationException class file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Exception;

/**
 * InvalidOperationException class.
 *
 * The call does not fit the state or the configuration of the object, such as scoring untrained.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
class InvalidOperationException extends \LogicException implements BayesianException
{
	use ErrorCodeTrait;
}
