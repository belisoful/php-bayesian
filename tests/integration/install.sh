#!/usr/bin/env bash
# Requires the package from an empty project, as an application would, and runs the example.
set -euo pipefail
package="$(cd "$(dirname "$0")/../.." && pwd)"
project="$(mktemp -d)"
trap 'rm -rf "$project"' EXIT
cd "$project"
cat > composer.json <<JSON
{
	"repositories": [{"type": "path", "url": "$package", "options": {"symlink": false, "versions": {"belisoful/php-bayesian": "0.1.x-dev"}}}],
	"require": {"belisoful/php-bayesian": "0.1.x-dev"},
	"minimum-stability": "dev"
}
JSON
composer install --no-interaction --no-progress --no-dev --quiet
test "$(ls vendor | tr '\n' ' ')" = "autoload.php belisoful composer " || { echo "unexpected packages were installed: $(ls vendor)"; exit 1; }
cp "$package/examples/spam-filter.php" .
sed -i.bak "s#__DIR__ . '/../vendor#__DIR__ . '/vendor#" spam-filter.php
output="$(php spam-filter.php)"
echo "$output"
grep -q '^win a free prize *spam' <<< "$output"
grep -q '^lunch with the team *ham' <<< "$output"
