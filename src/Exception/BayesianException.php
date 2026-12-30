<?php

/**
 * BayesianException interface file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Exception;

/**
 * BayesianException interface.
 *
 * Every exception this library throws implements it, so one `catch` covers them all.  Each
 * carries a stable code from {@see Messages} besides its English message, for a program that
 * branches on the failure or translates it.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
interface BayesianException extends \Throwable
{
	/**
	 * Returns the code of the failure, such as `bayesian_alpha_invalid`.
	 * @return string The code.
	 */
	public function getErrorCode(): string;

	/**
	 * Returns the values the message was made with, in the order of its `{0}`, `{1}` places.
	 * @return string[] The arguments.
	 */
	public function getArguments(): array;
}
