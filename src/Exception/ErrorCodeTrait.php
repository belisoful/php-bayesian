<?php

/**
 * ErrorCodeTrait trait file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Exception;

/**
 * ErrorCodeTrait trait.
 *
 * Implements {@see BayesianException} for a class that extends an SPL exception: the
 * constructor takes a code and the message's arguments, and makes the message from
 * {@see Messages}.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
trait ErrorCodeTrait
{
	/** @var string The code of the failure. */
	private string $errorCode;

	/** @var string[] The values the message was made with. */
	private array $arguments = [];

	/**
	 * @param string $errorCode The code, a key of {@see Messages::TEMPLATES}.
	 * @param string|\Throwable ...$arguments The message's arguments; a `Throwable` among them
	 * is not one of them but the previous exception.
	 */
	public function __construct(string $errorCode, string|\Throwable ...$arguments)
	{
		$previous = null;
		foreach ($arguments as $argument) {
			if ($argument instanceof \Throwable) {
				$previous = $argument;
			} else {
				$this->arguments[] = $argument;
			}
		}
		$this->errorCode = $errorCode;
		parent::__construct(Messages::format($errorCode, $this->arguments), 0, $previous);
	}

	/**
	 * {@see BayesianException::getErrorCode()}
	 * @return string The code.
	 */
	public function getErrorCode(): string
	{
		return $this->errorCode;
	}

	/**
	 * {@see BayesianException::getArguments()}
	 * @return string[] The arguments.
	 */
	public function getArguments(): array
	{
		return $this->arguments;
	}
}
