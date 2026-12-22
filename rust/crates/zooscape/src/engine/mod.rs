//! The exact engine port. Every module here mirrors a piece of the C# engine and is
//! differential-tested against it (see `dotnet/Oracle` and `docs/ORACLE_PROTOCOL.md`).

pub mod astar;
pub mod csharp;
pub mod dotnet_config;
pub mod dotnet_random;
pub mod dump;
pub mod game;
pub mod mapgen;
pub mod settings;

pub use game::{Game, GameError};
pub use settings::{PowerUpType, Settings};
