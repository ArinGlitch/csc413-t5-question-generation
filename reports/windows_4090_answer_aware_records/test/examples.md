# Preliminary Windows answer-aware examples

These two examples were selected by hand from the original test predictions and joined to their passages by ID. One illustrates a grounded question and one illustrates a factual failure. They are exploratory examples outside the frozen 50-item blinded sample.

## Grounded question

**Example ID** 56d2051ce7d4791d0090260a

**Supplied answer** Coldplay

**Passage**

> CBS broadcast Super Bowl 50 in the U.S., and charged an average of $5 million for a 30-second commercial during the game. The Super Bowl 50 halftime show was headlined by the British rock group Coldplay with special guest performers Beyoncé and Bruno Mars, who headlined the Super Bowl XLVII and Super Bowl XLVIII halftime shows, respectively. It was the third-most watched U.S. broadcast ever.

**Generated question** Who was the British rock group that headlined the Super Bowl 50 halftime show?

**Reference question** What band headlined half-time during Super Bowl 50?

The passage explicitly identifies Coldplay as the British rock group that headlined the halftime show, so the generated question asks for the supplied answer and preserves the reference question’s meaning.

## Failure

**Example ID** 56e05900231d4119001ac051

**Supplied answer** consultant

**Passage**

> In July 1888, Brown and Peck negotiated a licensing deal with George Westinghouse for Tesla's polyphase induction motor and transformer designs for $60,000 in cash and stock and a royalty of $2.50 per AC horsepower produced by each motor. Westinghouse also hired Tesla for one year for the large fee of $2,000 ($52,700 in today's dollars) per month to be a consultant at the Westinghouse Electric & Manufacturing Company's Pittsburgh labs.

**Generated question** What role did Westinghouse take in the labs of Westinghouse Electric & Manufacturing Company?

**Reference question** What was Tesla's position with Westinghouse?

The question assigns the consultant role to Westinghouse. The passage says Westinghouse hired Tesla as the consultant, so the generated question reverses the roles and cannot be answered with the supplied answer.
