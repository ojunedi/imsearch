/// <reference types="@raycast/api">

/* 🚧 🚧 🚧
 * This file is auto-generated from the extension's manifest.
 * Do not modify manually. Instead, update the `package.json` file.
 * 🚧 🚧 🚧 */

/* eslint-disable @typescript-eslint/ban-types */

type ExtensionPreferences = {
  /** Max Results - How many results to return per query */
  "limit": string,
  /** Sidecar Endpoint - URL of the local imsearch vector-search sidecar */
  "endpoint": string,
  /** Ollama Endpoint - URL of the local Ollama server */
  "ollamaEndpoint": string,
  /** Python Path - Python interpreter used to auto-spawn the sidecar */
  "pythonPath": string,
  /** imsearch Directory - Directory containing the imsearch package (used as cwd for the spawned sidecar) */
  "imsearchDir": string
}

/** Preferences accessible in all the extension's commands */
declare type Preferences = ExtensionPreferences

declare namespace Preferences {
  /** Preferences accessible in the `search` command */
  export type Search = ExtensionPreferences & {}
}

declare namespace Arguments {
  /** Arguments passed to the `search` command */
  export type Search = {}
}

