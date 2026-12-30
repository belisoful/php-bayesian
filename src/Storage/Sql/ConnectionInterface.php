<?php

/**
 * ConnectionInterface interface file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Storage\Sql;

use Belisoful\Bayesian\Exception\BayesianException;

/**
 * ConnectionInterface interface.
 *
 * The little that {@see \Belisoful\Bayesian\Storage\SqlStorage} needs of a database, so it can
 * run on a framework's own connection as well as on PDO ({@see PdoConnection}).  An
 * implementation passes statements through; every line of SQL is the storage's.
 *
 * Three things an implementation must get right:
 *
 * - **Parameters are bound as strings**, integers included, and never interpolated by hand.
 * - **A failed statement throws**, and the message of the exception, or of one before it in the
 *   chain, holds the driver's `SQLSTATE[...]`.  That is how the storage tells a deadlock, which
 *   it answers by running the transaction again, from an error.
 * - **{@see inTransaction()} is about this object's transaction, not the driver's view of it.**
 *   See there.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
interface ConnectionInterface
{
	/**
	 * Returns the kind of database, which decides the SQL dialect.
	 * @return string `sqlite`, `mysql` (MariaDB too) or `pgsql`.
	 */
	public function getDriver(): string;

	/**
	 * Runs a statement that returns no rows.
	 * @param string $sql The statement, with `:name` parameters.
	 * @param array<string, int|string> $parameters The values, keyed by parameter with its colon.
	 * @throws BayesianException|\Exception When the statement fails.
	 * @return int The number of rows it inserted, changed or deleted.
	 */
	public function execute(string $sql, array $parameters = []): int;

	/**
	 * Runs a statement and returns its rows.
	 * @param string $sql The statement, with `:name` parameters.
	 * @param array<string, int|string> $parameters The values, keyed by parameter with its colon.
	 * @throws BayesianException|\Exception When the statement fails.
	 * @return list<array<string, mixed>> The rows, keyed by column name as the statement spells it.
	 */
	public function query(string $sql, array $parameters = []): array;

	/**
	 * Begins a transaction.
	 * @throws BayesianException|\Exception When one is open already, or the database refuses.
	 */
	public function begin(): void;

	/**
	 * Commits the transaction.
	 * @throws BayesianException|\Exception When the database refuses.
	 */
	public function commit(): void;

	/**
	 * Rolls the transaction back.  A database that has already done so by itself, as MySQL does
	 * with a deadlock's victim, is not an error.
	 * @throws BayesianException|\Exception When the rollback fails.
	 */
	public function rollBack(): void;

	/**
	 * Returns whether the transaction begun with {@see begin()} is still to be ended.
	 *
	 * It is from {@see begin()} until a {@see commit()} or a {@see rollBack()} has taken effect.
	 * A commit the database refused leaves it true, even where the driver reports no
	 * transaction any more: the work was not saved and may be repeated.  When the commit took
	 * effect and something after it threw, such as an event handler, it is false: the work is
	 * saved, and repeating it would count it twice.
	 * @return bool Whether it is.
	 */
	public function inTransaction(): bool;
}
