const std = @import("std");

pub const Fact = struct {
    category: []const u8,
    text: []const u8,
};

pub const FACT_CATALOG = [_]Fact{
    // Animals
    .{ .category = "Animals", .text = "A group of flamingos is officially called a 'flamboyance'." },
    .{ .category = "Animals", .text = "Octopuses have three hearts, nine brains, and copper-based blue blood." },
    .{ .category = "Animals", .text = "Cows have best friends and get measurably stressed when separated from them." },
    .{ .category = "Animals", .text = "Wombat droppings are naturally cube-shaped to stop them from rolling down hills." },
    .{ .category = "Animals", .text = "Sea otters hold hands while sleeping so they do not drift away with the ocean current." },
    .{ .category = "Animals", .text = "Sloths can hold their breath underwater for up to 40 minutes—longer than dolphins." },
    .{ .category = "Animals", .text = "A shrimp's heart is located in its head." },
    .{ .category = "Animals", .text = "Pigeons can recognize human faces and remember who fed or shooed them away for years." },

    // Music
    .{ .category = "Music", .text = "Queen's 'Bohemian Rhapsody' was recorded in six different studios across 1975 using 180 separate vocal overdubs." },
    .{ .category = "Music", .text = "None of the Beatles could read or write sheet music; they composed entirely by ear." },
    .{ .category = "Music", .text = "The world's longest officially released song is over 138 hours long (PC III's 'The Rise and Fall of Bossanova')." },
    .{ .category = "Music", .text = "Plants have been shown in laboratory tests to grow measurably faster when exposed to jazz rather than heavy metal." },
    .{ .category = "Music", .text = "The cello strings on the Jaws theme (1975) were played so intensely that several snapped during the live recording session." },
    .{ .category = "Music", .text = "Prince played all 27 musical instruments heard on his debut album 'For You' himself." },

    // Movies & Pop Culture
    .{ .category = "Movies", .text = "In 'The Matrix' (1999), the iconic falling green digital rain code is actually composed of sushi recipes from a Japanese cookbook." },
    .{ .category = "Movies", .text = "The sound of Godzilla's iconic roar was created by rubbing a leather glove coated in pine tar along the strings of a double bass." },
    .{ .category = "Movies", .text = "Toy Story 2 was once accidentally completely deleted from Pixar's servers; it was saved because a technical director had a copy on her home computer on maternity leave." },
    .{ .category = "Movies", .text = "The iconic Wilhelm Scream has been used in over 400 films since its first appearance in 1951." },
    .{ .category = "Movies", .text = "The chocolate river in 'Willy Wonka & the Chocolate Factory' (1971) was made of 150,000 gallons of real water, cream, and cocoa—and spoiled after 3 days." },

    // Science & Tech
    .{ .category = "Science", .text = "There are more trees on planet Earth (approx 3 trillion) than stars in the Milky Way galaxy (approx 100-400 billion)." },
    .{ .category = "Science", .text = "A teaspoon of neutron star matter would weigh approximately 6 billion tons on Earth." },
    .{ .category = "Science", .text = "The Apollo 11 guidance computer had only 4 KB of RAM and 72 KB of ROM—less compute than a modern car key fob." },
    .{ .category = "Science", .text = "Honey never spoils; archaeologists have excavated 3,000-year-old pots of honey from Egyptian tombs that remain edible." },
    .{ .category = "Science", .text = "Bananas are naturally slightly radioactive because they are rich in Potassium-40 isotopes." },
    .{ .category = "Science", .text = "If you uncoiled all the DNA in your body end-to-end, it would stretch past Pluto and back twice." },

    // History & The Bizarre
    .{ .category = "History", .text = "In 1932, Australia fought an official military operation against emus called 'The Great Emu War'—and the emus won." },
    .{ .category = "History", .text = "Cleopatra lived closer in time to the Moon landing (1969) than to the construction of the Great Pyramid of Giza." },
    .{ .category = "History", .text = "Oxford University is older than the Aztec Empire; teaching began at Oxford in 1096, while the Aztec civilization was founded in 1325." },
    .{ .category = "History", .text = "In 1994, the first book ever bought on Amazon was 'Fluid Concepts and Creative Analogies: Computer Models of the Fundamental Mechanisms of Thought'." },
    .{ .category = "History", .text = "Nintendo was founded in 1889 as a Japanese playing card (Hanafuda) company, 100 years before the Game Boy." },
};

/// Returns a pseudorandom fact using a linear congruential generator (zero allocations).
pub fn getRandomFact(seed: u64) Fact {
    // 64-bit LCG step: x = (a*x + c) mod 2^64
    const a: u64 = 6364136223846793005;
    const c: u64 = 1442695040888963407;
    const next_state = seed *% a +% c;
    const idx = @as(usize, @intCast(next_state % FACT_CATALOG.len));
    return FACT_CATALOG[idx];
}

/// Returns a formatted trivia prompt string.
pub fn getTriviaDisplay(seed: u64) struct { category: []const u8, text: []const u8 } {
    const fact = getRandomFact(seed);
    return .{
        .category = fact.category,
        .text = fact.text,
    };
}

test "vectloki.facts: deterministic catalog retrieval and bounds" {
    const f0 = getRandomFact(42);
    try std.testing.expect(f0.text.len > 10);
    try std.testing.expect(f0.category.len > 0);

    // Verify all facts are non-empty and well-formed
    for (FACT_CATALOG) |f| {
        try std.testing.expect(f.category.len > 0);
        try std.testing.expect(f.text.len > 15);
    }
}
