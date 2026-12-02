# Preliminary Windows answer-agnostic examples

These two examples were selected by hand from the original test predictions and joined to their passages by ID. One illustrates a grounded question and one illustrates a factual failure. They are exploratory examples outside the frozen 50-item blinded sample.

## Grounded question

**Example ID** 56d2051ce7d4791d0090260a

**Passage**

> CBS broadcast Super Bowl 50 in the U.S., and charged an average of $5 million for a 30-second commercial during the game. The Super Bowl 50 halftime show was headlined by the British rock group Coldplay with special guest performers Beyoncé and Bruno Mars, who headlined the Super Bowl XLVII and Super Bowl XLVIII halftime shows, respectively. It was the third-most watched U.S. broadcast ever.

**Generated question** How much did CBS charge for a 30-second commercial during the Super Bowl?

**Reference question** What band headlined half-time during Super Bowl 50?

The passage explicitly gives the price as $5 million, so the generated question is answerable even though the reference asks who headlined the halftime show.

## Failure

**Example ID** 56be54bdacb8001400a50326

**Passage**

> The league announced on October 16, 2012, that the two finalists were Sun Life Stadium and Levi's Stadium. The South Florida/Miami area has previously hosted the event 10 times (tied for most with New Orleans), with the most recent one being Super Bowl XLIV in 2010. The San Francisco Bay Area last hosted in 1985 (Super Bowl XIX), held at Stanford Stadium in Stanford, California, won by the home team 49ers. The Miami bid depended on whether the stadium underwent renovations. However, on May 3, 2013, the Florida legislature refused to approve the funding plan to pay for the renovations, dealing a significant blow to Miami's chances.

**Generated question** In what year was the Super Bowl XLIV held in San Francisco?

**Reference question** When did the San Francisco Bay area last host the Super Bowl?

The generated question incorrectly places Super Bowl XLIV in San Francisco. The passage associates XLIV with South Florida in 2010 and identifies Super Bowl XIX as the San Francisco Bay Area game in 1985.
