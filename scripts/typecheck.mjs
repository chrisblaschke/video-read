// Use the compiler and Node declarations from the same npx sandbox, not a global install.
import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { delimiter, join } from "node:path";

const modules = process.env.PATH.split(delimiter).map(bin => join(bin, ".."))
  .find(dir => existsSync(join(dir, "typescript/bin/tsc")) && existsSync(join(dir, "@types/node/package.json")));
if (!modules) throw new Error("Run npm run typecheck to supply TypeScript and Node declarations.");
execFileSync(process.execPath, [
  join(modules, "typescript/bin/tsc"), "--noEmit", "--typeRoots", join(modules, "@types"),
], { stdio: "inherit" });
